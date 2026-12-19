import AppKit
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Adversarial checks of the app's last gate before input, checkpoint I1 (docs/live-validation.md).
/// Offline: dry-run commands only, no capture, no microphone, no posted events.
@Suite struct LiveAcceptanceTests {
    @MainActor func session(generation: Int = 3) throws -> ClientSession {
        let s = ClientSession(config: SessionConfig())
        s.handle(try Envelope.decode(#"{"type":"live.state","id":"e1","ts":0,"data":{"on":true,"provider":"local:custom:x"}}"#))
        s.fence.update(LiveDispatch(generation: generation, paused: false))
        return s
    }

    /// Wait for the input queue and the main thread, however loaded the Mac is.
    @MainActor func until(_ done: () -> Bool) async throws {
        for _ in 0..<500 where !done() { try await Task.sleep(nanoseconds: 10_000_000) }
    }

    func command(_ id: String, generation: Int? = 3) -> WireCommand {
        WireCommand(cmdID: id, line: "press a", mode: "dry-run", liveGeneration: generation)
    }

    /// Once `invalidate` has returned, nobody who holds the old ticket gets a yes.
    @Test func anOldTicketIsNeverAllowedAgain() async {
        let f = DispatchFence()
        f.update(LiveDispatch(generation: 1, paused: false))
        await withTaskGroup(of: Int.self) { group in
            for _ in 0..<8 {
                group.addTask {
                    var wrong = 0
                    for _ in 0..<2_000 {
                        let t = f.ticket
                        f.invalidate()
                        if f.refusal(ticket: t, generation: 1) == nil { wrong += 1 }
                    }
                    return wrong
                }
            }
            for await wrong in group { #expect(wrong == 0) }
        }
    }

    /// Stop three times with one command running and one waiting: one result each, and nothing starts.
    @MainActor @Test func repeatedStopsReportEachCommandOnce() async throws {
        let s = try session()
        var done = [String]()
        s.events.commandDone = { cmd, _ in done.append(cmd.cmd_id) }
        s.work.async { Thread.sleep(forTimeInterval: 0.1) }
        s.queue = [command("running"), command("waiting")]
        s.pump()
        let before = s.connection.sentEvents
        for _ in 0..<3 { s.halt(nack: .userInput) }
        try await until { s.connection.sentEvents - before >= 3 }
        try await Task.sleep(nanoseconds: 50_000_000)  // time for a report too many
        #expect(s.connection.sentEvents - before == 3)  // one nack, and a result for each command
        #expect(done.isEmpty && s.inFlight == nil && s.queue.isEmpty)
    }

    /// A command that arrives while the user may be interrupting is refused, and the same request may be tried again.
    @MainActor @Test func pausedInputIsRefusedAndNotLost() async throws {
        let s = try session()
        var errors = [String?]()
        s.events.commandDone = { _, out in errors.append(out.error) }
        for (id, paused) in [("a", true), ("b", false)] {
            s.fence.update(LiveDispatch(generation: 3, paused: paused))
            s.queue = [command(id)]
            s.pump()
            try await until { !s.busy }
        }
        #expect(errors == ["paused", nil])
    }

    /// When Live ends, its commands that are still on the way are dead. Others are not affected.
    @MainActor @Test func commandsOfAnEndedLiveSessionAreRefused() async throws {
        let s = try session()
        var errors = [String?]()
        s.events.commandDone = { _, out in errors.append(out.error) }
        s.handle(try Envelope.decode(#"{"type":"live.state","id":"e2","ts":0,"data":{"on":false}}"#))
        s.queue = [command("live"), command("task", generation: nil)]
        s.pump()
        try await until { errors.count == 2 }
        #expect(errors == ["superseded", nil])
    }

    /// A fast click only unpins. The app that a cancelled playback turn wanted to return to stays away.
    @MainActor @Test(arguments: [(#"{"restore":"no"}"#, 0), ("{}", 1)])
    func onlyATurnsOwnEndGoesBackToTheEarlierApp(data: String, returns: Int) throws {
        let s = try session()
        var activated = 0
        s.activate = { _ in activated += 1; return true }
        s.returnApp = try #require(Apps.frontmost)  // not this process: it can count as terminated
        s.liveBrowser = try #require(Apps.frontmost)
        for _ in 0..<2 { s.handle(try Envelope.decode(#"{"type":"live.restoreFocus","id":"e3","ts":0,"data":\#(data)}"#)) }
        #expect(activated == returns && s.returnApp == nil)
    }

    /// Where the two media stamps come from. The brain places sound and pictures on one timeline with them:
    /// both are read from the session clock when the chunk is sent or the frame is encoded.
    @MainActor @Test func mediaIsStampedWithTheSessionClock() throws {
        let s = try session()
        let start = s.clock.now()
        let first = s.micFrame(Data([1, 2]), seq: 7), second = s.micFrame(Data([3, 4]), seq: 8)
        #expect(start <= first.ts && first.ts <= second.ts && second.ts <= s.clock.now())
        #expect(first.kind == .pcm16 && first.seq == 7 && first.payload == Data([1, 2]))
        #expect(try MediaFrame.decode(first.encoded()) == first)  // the stamp survives the wire exactly

        var frames = [CapturedFrame]()
        let capturer = ScreenCapturer(options: CaptureOptions(), clock: s.clock) { frames.append($0) }  // never started
        let before = s.clock.now()
        capturer.send(Data([0]), width: 4, height: 4, changed: nil, area: capturer.display, windows: nil)
        let frame = try #require(frames.first)
        #expect(before <= frame.ts && frame.ts <= s.clock.now())
    }

    /// Finding 7. The planner is thinking or the user is being asked, so no command is in flight.
    /// The user takes the mouse. The brain never hears of it.
    @MainActor @Test func takeoverWithNothingInFlightReachesTheBrain() throws {
        let s = try session()
        let before = s.connection.sentEvents
        var arbiter = InputArbiter()
        s.userInput(arbiter.observe(ObservedInput(kind: .mouseDown, time: 1), agentBusy: s.busy))
        withKnownIssue("finding 7: takeover is reported only while a command is in flight") {
            #expect(s.connection.sentEvents > before)
        }
    }
}
