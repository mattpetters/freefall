import AVFoundation
import AppKit
import FreefallCore
import ScreenCaptureKit

/// 24 kHz mono PCM16LE of the target app's sound. `ts` is the session time of
/// the first sample. `seq` skips one number where audio was lost.
public struct PlaybackChunk: Equatable, Sendable {
    public let pcm: Data
    public let ts: Double
    public let seq: UInt32
}

public enum PlaybackEnd: String, Error, Sendable {
    case permissionDenied, ownApp, targetLost, notCapturable, streamFailed, stopped
}

/// Sound played by one app, for sound cues and the observer. Never speech input.
///
/// It takes the process instance that screen capture is bound to
/// (`ScreenCapturer.bound`), so there is no way to open it without a chosen app
/// and it never falls back to system sound. It ends for good when that process
/// exits: a relaunch or another target needs a new instance. The microphone
/// path does not depend on it.
public final class PlaybackCapture: NSObject, SCStreamOutput, SCStreamDelegate {
    /// Called on the capture queue while a lock is held: hand the chunk over
    /// with `async`, never `sync`. Nothing arrives once `stop()` has returned.
    public var onChunk: ((PlaybackChunk) -> Void)?
    /// Called at most once, when capture ends on its own after `start()` succeeded.
    public var onEnd: ((PlaybackEnd) -> Void)?

    /// First sequence number for the next instance on the same connection.
    public var nextSeq: UInt32 { locked { seq } }

    let target: ProcessIdentity
    let clock: SessionClock
    let queue = DispatchQueue(label: "freefall.playback")
    // Replaced by tests, which never touch permissions or other processes.
    var permitted: () -> Bool = { ScreenCapturer.hasPermission }
    var identify: (pid_t) -> ProcessIdentity? = { ProcessIdentity.of($0) }

    private let lock = NSRecursiveLock()
    private var ended: PlaybackEnd?
    var started = false  // set by start(); tests set it, having no stream
    private var stream: SCStream?
    private var exitWatch: DispatchSourceProcess?

    static let rate = 24_000.0
    /// A buffer this far from where the last one ended means lost audio. A
    /// smaller offset is clock drift or jitter, followed slowly.
    static let gap = 0.02
    static let follow = 0.05
    private var seq: UInt32
    private var chunker = PCMChunker()
    private var converter: PCMConverter?
    private var inputFormat: AVAudioFormat?
    private var anchor: Double?  // session time of this run's first sample
    private var heard = 0.0  // seconds of input in this run
    private var sent = 0  // samples emitted in this run

    public init(target: ProcessIdentity, clock: SessionClock, firstSeq: UInt32 = 1) {
        self.target = target
        self.clock = clock
        seq = firstSeq
    }

    private func locked<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    // MARK: - Lifecycle

    /// Throws `PlaybackEnd` and captures nothing unless the target's own sound
    /// can be isolated. It never asks for permission.
    public func start() async throws {
        do {
            try await open()
            try locked {
                if let ended { throw ended }
                started = true
            }
        } catch {
            end(.stopped)
            throw (error as? PlaybackEnd) ?? .streamFailed
        }
    }

    public func stop() { end(.stopped) }

    private func open() async throws {
        guard permitted() else { throw PlaybackEnd.permissionDenied }
        guard !Self.isFreefall(target.pid) else { throw PlaybackEnd.ownApp }
        guard alive() else { throw PlaybackEnd.targetLost }
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        guard let app = ScreenCapturer.capturableApp(pid: target.pid, in: content),
              let window = content.windows.first(where: {
                  $0.owningApplication?.processID == target.pid && $0.isOnScreen && $0.windowLayer == 0
              }),
              let display = content.displays.first(where: {
                  $0.frame.contains(CGPoint(x: window.frame.midX, y: window.frame.midY))
              }) ?? content.displays.first
        else { throw PlaybackEnd.notCapturable }
        let s = SCStream(filter: SCContentFilter(display: display, including: [app], exceptingWindows: []),
                         configuration: Self.configuration(), delegate: self)
        try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: queue)
        watchExit()
        try locked {
            if let ended { throw ended }
            stream = s
        }
        try await s.startCapture()
        // stop() during the start asked a stream that was not running yet.
        if locked({ ended != nil }) { try? await s.stopCapture() }
    }

    /// Audio only, in the wire format, so no resampling is expected. The
    /// picture is as small and rare as allowed and has no output.
    static func configuration() -> SCStreamConfiguration {
        let cfg = SCStreamConfiguration()
        cfg.capturesAudio = true
        cfg.excludesCurrentProcessAudio = true  // never our own voice
        cfg.sampleRate = Int(rate)
        cfg.channelCount = 1
        cfg.width = 2
        cfg.height = 2
        cfg.minimumFrameInterval = CMTime(value: 10, timescale: 1)
        return cfg
    }

    /// This process or an installed Freefall: capturing it would feed the
    /// agent's own voice back.
    static func isFreefall(_ pid: pid_t) -> Bool {
        if pid == ProcessInfo.processInfo.processIdentifier { return true }
        return NSRunningApplication(processIdentifier: pid)?.bundleIdentifier == "ai.freefall.app"
    }

    private func alive() -> Bool { ProcessIdentity.stillBound(target, current: identify(target.pid)) }

    /// A silent or quitting app may send no more buffers, so do not rely on them.
    func watchExit() {
        let watch = DispatchSource.makeProcessSource(identifier: target.pid, eventMask: .exit, queue: queue)
        watch.setEventHandler { [weak self] in self?.end(.targetLost) }
        locked { exitWatch = watch }
        watch.resume()
        if !alive() { end(.targetLost) }  // it exited before the watch began
    }

    private func end(_ why: PlaybackEnd) {
        let report: Bool = locked {
            guard ended == nil else { return false }
            ended = why
            exitWatch?.cancel()
            exitWatch = nil
            let s = stream
            stream = nil
            Task { try? await s?.stopCapture() }
            return started && why != .stopped
        }
        if report { onEnd?(why) }
    }

    // MARK: - Samples

    public func stream(_ stream: SCStream, didStopWithError error: Error) { end(.streamFailed) }

    public func stream(_ stream: SCStream, didOutputSampleBuffer sb: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio else { return }
        receive(sb, on: stream.synchronizationClock)
    }

    func receive(_ sb: CMSampleBuffer, on source: CMClock?) {
        let host = CMClockGetHostTimeClock()
        var pts = sb.presentationTimeStamp
        if let source, source != host { pts = CMSyncConvertTime(pts, from: source, to: host) }
        let age = (CMClockGetTime(host) - pts).seconds
        let frames = AVAudioFrameCount(sb.numSamples)
        // Without a believable capture time a sound cannot be placed: drop it.
        guard age.isFinite, (-0.1...5).contains(age), frames > 0, let description = sb.formatDescription else { return }
        let format = AVAudioFormat(cmAudioFormatDescription: description)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else { return }
        buffer.frameLength = frames
        guard CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sb, at: 0, frameCount: Int32(frames), into: buffer.mutableAudioBufferList) == noErr else { return }
        ingest(buffer, at: clock.now() - age)
    }

    /// `start` is the session time of the buffer's first sample.
    func ingest(_ buffer: AVAudioPCMBuffer, at start: Double) {
        guard start >= 0 else { return }
        guard alive() else { return end(.targetLost) }
        locked {
            guard ended == nil else { return }
            if let a = anchor {
                let off = start - (a + heard)
                if abs(off) > Self.gap || buffer.format != inputFormat {
                    if let tail = chunker.flush() { emit(tail) }
                    seq &+= 1
                    anchor = nil
                } else {
                    anchor = a + off * Self.follow
                }
            }
            if anchor == nil {
                anchor = start
                heard = 0
                sent = 0
                inputFormat = buffer.format
                converter = PCMConverter(from: buffer.format)
                converter?.converter.downmix = true
            }
            guard let converter else { return end(.streamFailed) }
            heard += Double(buffer.frameLength) / buffer.format.sampleRate
            for chunk in chunker.push(converter.convert(buffer)) { emit(chunk) }
        }
    }

    private func emit(_ pcm: Data) {
        guard ended == nil, let anchor else { return }
        let chunk = PlaybackChunk(pcm: pcm, ts: anchor + Double(sent) / Self.rate, seq: seq)
        sent += pcm.count / 2
        seq &+= 1
        onChunk?(chunk)
    }
}
