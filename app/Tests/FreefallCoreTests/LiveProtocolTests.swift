import Foundation
import Testing
@testable import FreefallCore

@Suite struct LiveProtocolTests {
    @Test func recoveryCancelsStaleRetriesAndBoundsFailures() throws {
        var recovery = LiveRecovery()
        let initial = recovery.next()
        let first = try #require(initial)
        #expect(recovery.current(first.revision))
        recovery.invalidate()
        #expect(!recovery.current(first.revision))
        #expect(recovery.next()?.delay == 1)
        let finalRetry = recovery.next()
        let last = try #require(finalRetry)
        #expect(recovery.next() == nil)
        recovery.reset()
        #expect(!recovery.current(last.revision))
        #expect(recovery.next()?.delay == 0.5)
    }

    func envelope(_ json: String) throws -> Envelope { try Envelope.decode(json) }

    @Test func liveEventsDecodeFromTheBrain() throws {
        let s = try envelope(#"{"type":"live.state","id":"e1","ts":1,"data":{"on":true,"provider":"gemini-live:gemini-4-live","fps":1.0,"audio_rate":24000}}"#)
        let state = try s.payload(LiveState.self)
        #expect(state.on && state.provider == "gemini-live:gemini-4-live" && state.fps == 1.0 && state.error == nil)

        let t = try envelope(#"{"type":"live.transcript","id":"e2","ts":1,"data":{"role":"user","text":"search for Jev","final":false}}"#)
        #expect(try t.payload(LiveTranscript.self) == LiveTranscript(role: "user", text: "search for Jev", final: false))

        let a = try envelope(#"{"type":"live.activity","id":"e3","ts":1,"data":{"who":"agent","active":false,"interrupted":true}}"#)
        #expect(try a.payload(LiveActivity.self).interrupted == true)

        let q = try envelope(#"{"type":"ax.query","id":"e4","ts":1,"data":{"query_id":"ax_1"}}"#)
        #expect(try q.payload(AXQuery.self).query_id == "ax_1")
    }

    @Test func liveStateDetailNamesTheModelWhenOnAndTheReasonWhenOff() throws {
        func detail(_ data: String) throws -> String? {
            try envelope(#"{"type":"live.state","id":"e1","ts":1,"data":\#(data)}"#).payload(LiveState.self).detail
        }
        #expect(try detail(#"{"on":true,"provider":"gemini-live:gemini-4-live","fps":1.0}"#) == "gemini-4-live · 1 fps")
        #expect(try detail(#"{"on":false,"provider":"gemini-live:gemini-4-live","error":"Live needs a Gemini API key"}"#) == "Live needs a Gemini API key")
        #expect(try detail(#"{"on":false,"provider":"gemini-live:gemini-4-live"}"#) == nil)  // a normal stop
    }

    @Test func axResultEncodesElementsInFramePixels() throws {
        let r = AXResult(queryID: "ax_1", app: "FixtureApp", elements: [
            AXElementInfo(role: "AXTextField", placeholder: "Search", id: "search-field", x: 907, y: 558, w: 259, h: 20),
        ], windows: [[900, 500, 420, 340]], frame: [1280, 831], windowID: 41)
        let v = try JSONValue.from(r)
        let env = Envelope(type: EventType.axResult, ts: 2, data: v)
        let back = try Envelope.decode(try env.encoded()).payload(AXResult.self)
        #expect(back == r)
        #expect(try env.encoded().contains("\"placeholder\":\"Search\""))
        #expect(back.windows == [[900, 500, 420, 340]] && back.window_id == 41)
        let table = AXElements(table: "e1", frameSeq: 9, frame: [10, 10], elements: nil, unchanged: true, windowID: 0)
        #expect(try Envelope(type: EventType.axElements, ts: 2, data: JSONValue.from(table)).encoded().contains("\"window_id\":0"))
        #expect(try !env.encoded().contains("\"title\""))  // nil fields are omitted
    }

    @Test func appNeverStartsTheQwenStubOrTheFake() {
        #expect(LiveProviders.forApp("qwen:qwen3.8-omni-flash-realtime") == LiveProviders.appDefault)
        #expect(LiveProviders.forApp("dashscope:x") == LiveProviders.appDefault)
        #expect(LiveProviders.forApp("fake:fixture") == LiveProviders.appDefault)
        #expect(LiveProviders.forApp(nil) == LiveProviders.appDefault)
        #expect(LiveProviders.forApp("openai-realtime:gpt-realtime-2.1") == "openai-realtime:gpt-realtime-2.1")
        #expect(LiveProviders.forApp("gemini-live:gemini-4-live") == "gemini-live:gemini-4-live")
    }

    @Test func aLocalModelGetsLocalLiveWithNoKey() {
        #expect(LiveProviders.forApp(nil, localModel: true) == "local")
        #expect(LiveProviders.forApp("fake:fixture", localModel: true) == "local")
        #expect(LiveProviders.forApp("gemini-live:gemini-4-live", localModel: true) == "gemini-live:gemini-4-live")  // a saved choice wins
        #expect(BrainLaunch.brainKeyAccounts(provider: "Custom server", liveProvider: "local") == ["FREEFALL_CUSTOM_API_KEY", "OPENAI_API_KEY"])
    }

    @Test func sessionCreateAdvertisesLiveCapabilities() throws {
        let c = SessionCreate(displays: [], mode: .background, inputBackend: "pid-events")
        #expect(c.capabilities == ["ax.query", "ax.elements", "live", "voice.out", "sound.cues", "live.focus", "live.window", "live.refreshCapture", "live.bindFrame",
                                   "live.settings.v1", "live.dispatchFence.v1", "live.playback.v1"])
    }

    @Test func voiceFramesRoundTrip() throws {
        let pcm = Data([1, 0, 255, 127])
        let m = MediaFrame(kind: .voice, ts: 3.5, seq: 7, payload: pcm)
        let back = try MediaFrame.decode(m.encoded())
        #expect(back.kind == .voice && back.payload == pcm && back.seq == 7)
        #expect(m.encoded().first == 0x03)
    }
}
