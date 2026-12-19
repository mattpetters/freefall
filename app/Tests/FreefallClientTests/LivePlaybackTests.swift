import AVFoundation
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// `live.playback`: when the app may capture its target's sound, and that nothing is left running.
/// Offline: no capture stream, permission prompt, sound or connection.
@Suite struct LivePlaybackTests {
    @MainActor func session(target: String? = "com.example.Player", allowed: String? = "com.example.Player",
                            brain: String = Freefall.defaultBrainURL) throws -> ClientSession {
        var config = SessionConfig()
        config.mode = .background
        config.targetApp = target
        config.brainURL = URL(string: brain)!
        let s = ClientSession(config: config)
        s.playbackApp = allowed
        s.openPlayback = { c in
            c.identify = { _ in PlaybackCaptureTests.app }
            c.started = true
        }
        s.capturer = ScreenCapturer(options: CaptureOptions(), clock: s.clock) { _ in }  // never started
        s.capturer?.bound = PlaybackCaptureTests.app
        try live(s, on: true)
        return s
    }

    @MainActor func live(_ s: ClientSession, on: Bool) throws {
        s.handle(try Envelope.decode(#"{"type":"live.state","id":"e1","ts":0,"data":{"on":\#(on),"provider":"local:custom:x"}}"#))
    }

    @MainActor func ask(_ s: ClientSession, on: Bool = true, id: String = "p1", app: String = "com.example.Player") throws {
        s.handle(try Envelope.decode(#"{"type":"live.playback","id":"e2","ts":0,"data":{"id":"\#(id)","on":\#(on),"app":"\#(app)"}}"#))
    }

    @MainActor func until(_ done: () -> Bool) async throws {
        for _ in 0..<500 where !done() { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(done())
    }

    func sound() -> AVAudioPCMBuffer { PlaybackCaptureTests().buffer(frames: 4800) }

    @MainActor @Test func theTargetsSoundIsSentAsItsOwnKind() async throws {
        let s = try session()
        let events = s.connection.sentEvents
        try ask(s)
        try await until { s.playback?.started == true && s.connection.sentEvents == events + 1 }
        s.playback?.ingest(sound(), at: 1)
        try await until { s.connection.sentFrames > 0 }
        let m = MediaFrame(kind: .playback, ts: 1.5, seq: 3, payload: Data([1, 0]))
        #expect(m.encoded().first == 0x04)
        #expect(try MediaFrame.decode(m.encoded()) == m)
    }

    @MainActor @Test func onlyTheAllowedTargetOfALocalLiveSessionIsHeard() async throws {
        let refused = try [
            session(target: nil), session(allowed: nil), session(allowed: "com.example.Other"),
            session(brain: "ws://192.168.1.5:8765/v1/session"),
        ]
        for s in refused {
            let events = s.connection.sentEvents
            try ask(s)
            #expect(s.connection.sentEvents == events + 1)  // the refusal
        }
        let other = try session()
        try ask(other, app: "com.example.Other")
        let off = try session()
        try live(off, on: false)
        try ask(off)
        try await Task.sleep(nanoseconds: 50_000_000)
        #expect((refused + [other, off]).allSatisfy { $0.playback == nil })
    }

    @MainActor @Test(arguments: ["brain", "live off", "stop", "escape", "switch", "close", "stop live"])
    func everyStopEndsTheCapture(how: String) async throws {
        let s = try session()
        try ask(s)
        try await until { s.playback?.started == true }
        let c = try #require(s.playback)
        switch how {
        case "brain": try ask(s, on: false)
        case "live off": try live(s, on: false)
        case "stop": s.userStop()
        case "escape": s.userInput(.killAll)
        case "switch": s.playbackApp = nil
        case "close": s.close()
        default: s.stopLive()
        }
        #expect(s.playback == nil)
        let frames = s.connection.sentFrames, seq = c.nextSeq
        c.ingest(sound(), at: 1)
        try await Task.sleep(nanoseconds: 30_000_000)
        #expect(c.nextSeq == seq && s.connection.sentFrames == frames)
    }

    @MainActor @Test func aStopWhileTheCaptureStartsLeavesNothing() async throws {
        let s = try session()
        var opened: PlaybackCapture?
        s.openPlayback = { c in
            opened = c
            try await Task.sleep(nanoseconds: 50_000_000)
            c.started = true
        }
        try ask(s)
        try await until { opened != nil }
        try ask(s, on: false)
        let events = s.connection.sentEvents
        try await Task.sleep(nanoseconds: 100_000_000)
        opened?.ingest(sound(), at: 1)
        #expect(s.playback == nil && s.connection.sentEvents == events && s.connection.sentFrames == 0)
    }

    @MainActor @Test func aLateEndOfAnOldRequestDoesNotStopTheNewOne() async throws {
        let s = try session()
        try ask(s)
        try await until { s.playback?.started == true }
        let first = try #require(s.playback)
        try ask(s, id: "p2")
        try await until { s.playback != nil && s.playback !== first }
        try ask(s, on: false, id: "p1")
        #expect(s.playback != nil && first.nextSeq < s.playback!.nextSeq)
    }

    @MainActor @Test func aLostTargetIsReported() async throws {
        let s = try session()
        try ask(s)
        try await until { s.playback?.started == true }
        let events = s.connection.sentEvents
        s.playback?.identify = { _ in nil }
        s.playback?.ingest(sound(), at: 1)
        try await until { s.playback == nil }
        #expect(s.connection.sentEvents == events + 1)
    }
}
