import AVFoundation
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Offline: generated buffers only. No capture stream, permission prompt or sound.
@Suite struct PlaybackCaptureTests {
    static let app = ProcessIdentity(pid: 4242, startSec: 1, startUsec: 2)

    final class Sink {
        var chunks: [PlaybackChunk] = []
        var ends: [PlaybackEnd] = []
        var alive: ProcessIdentity? = PlaybackCaptureTests.app
        var samples: [Int16] {
            chunks.flatMap { c in c.pcm.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) } }
        }
    }

    func capture(firstSeq: UInt32 = 1) -> (PlaybackCapture, Sink) {
        let sink = Sink()
        let c = PlaybackCapture(target: Self.app, clock: SessionClock(), firstSeq: firstSeq)
        c.permitted = { true }
        c.identify = { _ in sink.alive }
        c.onChunk = { sink.chunks.append($0) }
        c.onEnd = { sink.ends.append($0) }
        return (c, sink)
    }

    /// Silence with single full-scale clicks (2 ms) at the given input frames.
    func buffer(rate: Double = 24_000, channels: AVAudioChannelCount = 1, frames: Int = 480, from first: Int = 0,
                clicks: [Int] = []) -> AVAudioPCMBuffer {
        let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: channels)!
        let b = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))!
        b.frameLength = b.frameCapacity
        for ch in 0..<Int(channels) {
            for i in 0..<frames {
                let n = first + i
                let on = clicks.contains { n >= $0 && n < $0 + Int(rate * 0.002) }
                // Only the last channel sounds, so a mono mix must include it.
                b.floatChannelData![ch][i] = on && ch == Int(channels) - 1 ? 0.8 : 0
            }
        }
        return b
    }

    @Test func refusesWithoutPermissionAndCapturesNothing() async {
        let (c, sink) = capture()
        c.permitted = { false }
        await #expect(throws: PlaybackEnd.permissionDenied) { try await c.start() }
        c.ingest(buffer(frames: 4800), at: 1)
        #expect(sink.chunks.isEmpty && sink.ends.isEmpty)
    }

    @Test func refusesFreefallItself() async {
        let me = ProcessIdentity.of(ProcessInfo.processInfo.processIdentifier)!
        let c = PlaybackCapture(target: me, clock: SessionClock())
        c.permitted = { true }
        await #expect(throws: PlaybackEnd.ownApp) { try await c.start() }
    }

    @Test func refusesAReplacedTarget() async {
        let (c, sink) = capture()
        sink.alive = ProcessIdentity(pid: 4242, startSec: 9, startUsec: 9)  // same pid, another process
        await #expect(throws: PlaybackEnd.targetLost) { try await c.start() }
    }

    @Test func asksForTheWireFormatWithoutOurOwnSound() {
        let cfg = PlaybackCapture.configuration()
        #expect(cfg.capturesAudio && cfg.excludesCurrentProcessAudio)
        #expect(cfg.sampleRate == 24_000 && cfg.channelCount == 1)
    }

    @Test func stampsEachChunkWithItsFirstSample() {
        let (c, sink) = capture(firstSeq: 7)
        for k in 0..<10 { c.ingest(buffer(from: k * 480), at: 5 + Double(k) * 0.02) }
        #expect(sink.chunks.map(\.seq) == [7, 8, 9, 10, 11])
        #expect(sink.chunks.allSatisfy { $0.pcm.count == 1920 })
        for (k, chunk) in sink.chunks.enumerated() { #expect(abs(chunk.ts - (5 + Double(k) * 0.04)) < 1e-6) }
        #expect(c.nextSeq == 12)
    }

    @Test(arguments: [24_000.0, 44_100.0, 48_000.0])
    func resamplingKeepsSoundsInPlace(rate: Double) {
        let (c, sink) = capture()
        let frames = Int(rate / 50), click = Int(rate * 0.5)
        for k in 0..<50 {
            c.ingest(buffer(rate: rate, channels: 2, frames: frames, from: k * frames, clicks: [click]), at: 3 + Double(k) * 0.02)
        }
        let peak = sink.samples.map { abs(Int($0)) }.max() ?? 0
        let first = sink.samples.firstIndex { abs(Int($0)) > peak / 2 }
        #expect(peak > 5_000)
        let at = sink.chunks[0].ts + Double(first ?? 0) / 24_000
        #expect(abs(at - 3.5) < 0.0005, "\(rate) Hz: off by \((at - 3.5) * 1000) ms")
    }

    @Test func followsADriftingDeviceClock() {
        let (c, sink) = capture()
        let slow = 1.0005  // 500 ppm: 30 ms over a minute
        for k in 0..<3000 { c.ingest(buffer(), at: 1 + Double(k) * 0.02 * slow) }
        for (k, chunk) in sink.chunks.enumerated() { #expect(abs(chunk.ts - (1 + Double(k) * 0.04 * slow)) < 0.001) }
        #expect(sink.chunks.last?.seq == UInt32(sink.chunks.count))  // no false gap
    }

    @Test func lostAudioSkipsASequenceNumberAndRestartsTheCount() {
        let (c, sink) = capture()
        for k in 0..<3 { c.ingest(buffer(), at: 1 + Double(k) * 0.02) }
        for k in 0..<2 { c.ingest(buffer(), at: 1.16 + Double(k) * 0.02) }  // 100 ms missing
        #expect(sink.chunks.map(\.seq) == [1, 2, 4])
        #expect(sink.chunks.map(\.pcm.count) == [1920, 960, 1920])  // what was heard before the gap is kept
        #expect(abs(sink.chunks[2].ts - 1.16) < 1e-6)
    }

    @Test func aFormatChangeCountsAsAGap() {
        let (c, sink) = capture()
        for k in 0..<2 { c.ingest(buffer(), at: 1 + Double(k) * 0.02) }
        for k in 0..<4 { c.ingest(buffer(rate: 48_000, frames: 960), at: 1.04 + Double(k) * 0.02) }
        #expect(sink.chunks.prefix(2).map(\.seq) == [1, 3])
        #expect(abs(sink.chunks[1].ts - 1.04) < 1e-6)
    }

    @Test func stopsForGoodWhenTheTargetIsReplaced() {
        let (c, sink) = capture()
        c.started = true
        for k in 0..<4 { c.ingest(buffer(), at: 1 + Double(k) * 0.02) }
        let before = sink.chunks
        sink.alive = ProcessIdentity(pid: 4242, startSec: 9, startUsec: 9)
        c.ingest(buffer(frames: 4800), at: 1.08)
        sink.alive = Self.app
        c.ingest(buffer(frames: 4800), at: 1.28)
        #expect(sink.chunks == before && before.count == 2)
        #expect(sink.ends == [.targetLost])
    }

    @Test func noticesTheTargetExitingWithoutAnyAudio() async throws {
        let child = Process()
        child.executableURL = URL(fileURLWithPath: "/bin/cat")
        child.standardInput = Pipe()
        try child.run()
        let c = PlaybackCapture(target: try #require(ProcessIdentity.of(child.processIdentifier)), clock: SessionClock())
        var chunks = 0
        c.onChunk = { _ in chunks += 1 }
        c.watchExit()
        c.ingest(buffer(frames: 960), at: 1)
        #expect(chunks == 1)
        child.terminate()
        child.waitUntilExit()
        c.identify = { _ in c.target }  // only the exit watch may end it now
        try await Task.sleep(nanoseconds: 300_000_000)
        c.ingest(buffer(frames: 960), at: 1.04)
        #expect(chunks == 1)
    }

    @Test func nothingArrivesAfterStop() {
        let (c, sink) = capture()
        c.onChunk = { sink.chunks.append($0); c.stop() }  // stop from inside the callback
        c.ingest(buffer(frames: 4800), at: 1)
        c.ingest(buffer(frames: 4800), at: 1.2)
        #expect(sink.chunks.count == 1 && sink.ends.isEmpty)
    }

    @Test func placesSampleBuffersByTheirCaptureTime() throws {
        func sample(age: Double) throws -> CMSampleBuffer {
            let b = buffer(frames: 960)
            var out: CMSampleBuffer?
            let pts = CMClockGetTime(CMClockGetHostTimeClock()) - CMTime(seconds: age, preferredTimescale: 1_000_000_000)
            var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 24_000), presentationTimeStamp: pts,
                                            decodeTimeStamp: .invalid)
            CMSampleBufferCreate(allocator: nil, dataBuffer: nil, dataReady: false, makeDataReadyCallback: nil, refcon: nil,
                                 formatDescription: b.format.formatDescription, sampleCount: 960, sampleTimingEntryCount: 1,
                                 sampleTimingArray: &timing, sampleSizeEntryCount: 0, sampleSizeArray: nil, sampleBufferOut: &out)
            let sb = try #require(out)
            #expect(CMSampleBufferSetDataBufferFromAudioBufferList(
                sb, blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: 0, bufferList: b.audioBufferList) == noErr)
            return sb
        }
        let sink = Sink()
        let clock = SessionClock(startNanos: DispatchTime.now().uptimeNanoseconds - 10_000_000_000)
        let c = PlaybackCapture(target: Self.app, clock: clock)
        c.identify = { _ in Self.app }
        c.onChunk = { sink.chunks.append($0) }
        let want = clock.now() - 0.25
        c.receive(try sample(age: 0.25), on: nil)
        #expect(sink.chunks.count == 1)
        #expect(abs(sink.chunks[0].ts - want) < 0.05)
        for age in [60, -60.0] { c.receive(try sample(age: age), on: nil) }  // not believable
        #expect(sink.chunks.count == 1)
    }
}
