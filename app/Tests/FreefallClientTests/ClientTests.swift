import AVFoundation
import CoreGraphics
import Foundation
import Security
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Everything here is offline: no screen capture, no microphone, no posted events.
@Suite struct ClientTests {
    // MARK: Executor, dry-run

    @Test func wireModeCannotUpgradeInput() {
        var config = SessionConfig()
        config.mode = .drive
        let s = ClientSession(config: config)
        func backend(_ mode: String?) -> InputMode? {
            s.backend(for: WireCommand(cmdID: "c", line: "press a", frameSeq: nil, mode: mode))?.mode
        }
        #expect(backend("dry-run") == .dryRun)
        #expect(backend("drive") == nil)
        #expect(backend("background") == nil)
        #expect(backend(nil) == nil)
        s.userStop()
        #expect(backend("dry-run") == nil)
    }

    @Test func elementCommandsAreRefusedOutsideTheTargetApp() {
        let node = AXNode.application(pid: 1)  // launchd: never acted on, only its pid is read
        let snap = ElementSnapshot(role: "AXButton", name: "Send", frame: [0, 0, 10, 10], enabled: true, pid: 1)
        // No target app: no element command runs, in any mode.
        for mode in InputMode.allCases {
            let out = Executor(mode: mode).executeElement(.pressElement(n: 1), node: node, expected: snap, mapping: nil)
            #expect(!out.ok && out.error == "no_target_app" && out.planned.isEmpty)
        }
        // The element belongs to another process than the target: refused before any AX read or action.
        let finder = Executor(mode: .background, targetApp: "com.apple.finder")
        if Apps.find("com.apple.finder") != nil {
            let out = finder.executeElement(.pressElement(n: 1), node: node, expected: snap, mapping: nil)
            #expect(!out.ok && out.error == "off_target_element" && finder.postedCount == 0)
        }
        // Element lines never run through the pixel path.
        let out = Executor(mode: .dryRun).execute(.pressElement(n: 1), mapping: nil)
        #expect(!out.ok && out.error?.hasPrefix("bad_command") == true)
    }

    @Test func driveTypeIntoElementNeverSendsKeysToAnotherApp() {
        // A field that takes AX focus but rejects AX text (web views, Electron),
        // while another app (pid 999) stays frontmost: no key event may be posted.
        let poster = RecordingPoster()
        let e = Executor(mode: .drive, targetApp: "FixtureApp", poster: poster)
        e.frontmostPID = { 999 }
        e.frontmostWait = 0.05
        var clicks = 0
        let out = e.typeIntoElement("Jev", pid: 42, mapping: nil, focus: { true }, axInsert: { nil },
                                    clickCenter: { clicks += 1; return ExecOutcome(ok: true, via: "stub-click") })
        #expect(!out.ok && out.error == "off_target_element")
        #expect(clicks == 1)  // it tried to bring the target forward first
        #expect(poster.log.isEmpty && e.postedCount == 0)
        // A refused click (e.g. another window covers the field) also posts no keys.
        let blocked = e.typeIntoElement("Jev", pid: 42, mapping: nil, focus: { false }, axInsert: { nil },
                                        clickCenter: { ExecOutcome(ok: false, error: "off_target_window: blocked", via: "none") })
        #expect(blocked.error == "off_target_window: blocked" && poster.log.isEmpty)
        // Once the target is frontmost the key fallback runs (recorded here, not posted).
        e.frontmostPID = { 42 }
        let typed = e.typeIntoElement("Jev", pid: 42, mapping: nil, focus: { true }, axInsert: { nil },
                                      clickCenter: { Issue.record("no click needed"); return ExecOutcome(ok: true, via: "x") })
        #expect(typed.ok && poster.log.contains { $0.0.kind == .unicode && $0.0.text == "Jev" })
    }

    @Test func backgroundTypeIntoElementKeepsItsKeyFallback() {
        // Background mode posts keys to the target's pid, so frontmost does not matter.
        let poster = RecordingPoster()
        let e = Executor(mode: .background, targetApp: "FixtureApp", poster: poster)
        e.frontmostPID = { 999 }
        let out = e.typeIntoElement("Jev", pid: 42, mapping: nil, focus: { true }, axInsert: { nil },
                                    clickCenter: { Issue.record("no click in background"); return ExecOutcome(ok: true, via: "x") })
        // Not refused for frontmost; whatever it posts goes to one process, never the system stream.
        #expect(out.error != "off_target_element")
        #expect(poster.log.allSatisfy { $0.1 != .system })
    }

    @Test func dryRunSessionChecksElementsAgainstItsTarget() {
        var config = SessionConfig()
        config.targetApp = "FixtureApp"
        let s = ClientSession(config: config)
        #expect(s.backend(for: WireCommand(cmdID: "c", line: "press #1", mode: "dry-run"))?.targetApp == "FixtureApp")
    }

    @Test func failedChordReleasesPostedModifier() {
        final class FailingPoster: EventPoster {
            var sent = [OSEvent]()
            func post(_ e: OSEvent, to target: PostTarget) throws {
                if e.key == "a" { throw PostError.noPostAccess }
                sent.append(e)
            }
        }
        let poster = FailingPoster()
        let ex = Executor(mode: .drive, poster: poster)
        #expect(!ex.execute(.press(keys: ["cmd", "a"]), mapping: nil).ok)
        #expect(poster.sent.map(\.kind) == [.keyDown, .keyUp])
        #expect(ex.held.isEmpty)
    }

    /// Drive mode posts HID events, which land on whatever is under the
    /// point: with a target app, a press off its windows posts nothing and
    /// returns an error line the planner can act on.
    @Test func driveRefusesPressesOffTheTargetWindows() {
        let poster = RecordingPoster()
        let ex = Executor(mode: .drive, targetApp: "FixtureApp", poster: poster)
        ex.windowStack = { [StackedWindow(x: 100, y: 100, w: 200, h: 100, isTarget: true),
                            StackedWindow(x: 400, y: 100, w: 100, h: 100, isTarget: true)] }
        ex.pointerLocation = { (350, 150) }
        let m = Mapping(shotW: 1000, shotH: 1000, display: DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 1000, heightPt: 1000, scale: 1))

        let gap = ex.execute(.click(x: 350, y: 150, button: .left, count: 1), mapping: m)
        #expect(!gap.ok && gap.error?.hasPrefix("off_target_window: ") == true && gap.error!.contains("FixtureApp"))
        #expect(!ex.execute(.click(x: 96, y: 150, button: .left, count: 1), mapping: m).ok)  // padding
        #expect(!ex.execute(.holdMouse(button: .left), mapping: m).ok)  // at the pointer, in the gap
        #expect(poster.log.isEmpty && ex.held.isEmpty)

        let hit = ex.execute(.click(x: 150, y: 150, button: .left, count: 1), mapping: m)
        #expect(hit.ok && hit.via == "hid-events")
        #expect(poster.log.map(\.0.kind) == [.mouseMove, .mouseDown, .mouseUp])
        // Typing has no point and is not affected.
        #expect(ex.execute(.press(keys: ["a"]), mapping: m).ok)

        // Another app's window on top of the target's: the visible part
        // posts, the covered part posts nothing.
        ex.windowStack = { [StackedWindow(x: 120, y: 120, w: 60, h: 40, isTarget: false),
                            StackedWindow(x: 100, y: 100, w: 200, h: 100, isTarget: true)] }
        poster.clear()
        let covered = ex.execute(.click(x: 150, y: 150, button: .left, count: 1), mapping: m)
        #expect(!covered.ok && covered.error == "off_target_window: blocked by another app's window")
        #expect(poster.log.isEmpty)
        #expect(ex.execute(.click(x: 250, y: 150, button: .left, count: 1), mapping: m).ok)

        // Target app gone: nothing is pressed.
        ex.windowStack = { nil }
        #expect(ex.execute(.click(x: 150, y: 150, button: .left, count: 1), mapping: m).error == "no_target_app")
        // Without a target app (whole display) there is nothing to check.
        let free = Executor(mode: .drive, poster: RecordingPoster())
        free.windowStack = { [] }
        #expect(free.execute(.click(x: 350, y: 150, button: .left, count: 1), mapping: m).ok)
    }

    /// One CGWindowListCopyWindowInfo row.
    func row(_ pid: Int32, layer: Int, _ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat,
             alpha: Double = 1, number: Int = 0, name: String? = nil) -> [String: Any] {
        var r: [String: Any] = [kCGWindowOwnerPID as String: NSNumber(value: pid), kCGWindowLayer as String: NSNumber(value: layer),
         kCGWindowAlpha as String: NSNumber(value: alpha), kCGWindowNumber as String: NSNumber(value: number),
         kCGWindowBounds as String: ["X": x, "Y": y, "Width": w, "Height": h] as [String: CGFloat]]
        if let name { r[kCGWindowOwnerName as String] = name }
        return r
    }

    /// Every layer counts: a floating panel, banner, Dock or menu from
    /// another app over the target takes the click, so the point is refused.
    @Test func clickStackCountsWindowsOnEveryLayer() {
        let target: Int32 = 500, other: Int32 = 600, own: Int32 = 700
        func refused(_ info: [[String: Any]], _ x: Double, _ y: Double,
                     clickThrough: Set<Int> = [], takingClicks: [CGRect] = []) -> Bool {
            let stack = Executor.clickStack(info, target: target, own: own, ownClickThrough: clickThrough, ownTakingClicks: takingClicks)
            return CaptureSource.offWindow([OSEvent(.mouseDown, x: x, y: y)], stack: stack, pointer: (0, 0)) != nil
        }
        let base = row(target, layer: 0, 100, 100, 400, 300)

        // Floating panel (layer 3) from another pid over the target.
        let panel = [row(other, layer: 3, 150, 150, 100, 80), base]
        #expect(refused(panel, 200, 200))
        #expect(!refused(panel, 400, 300))
        // Notification banner (layer 23), Dock (layer 20), another app's menu (layer 101).
        #expect(refused([row(other, layer: 23, 300, 100, 200, 60), base], 350, 120))
        #expect(refused([row(other, layer: 20, 0, 350, 800, 80), base], 200, 380))
        #expect(refused([row(other, layer: 101, 120, 120, 150, 200), base], 130, 130))
        // A transparent (alpha 0) window from another app does not block.
        #expect(!refused([row(other, layer: 3, 150, 150, 100, 80, alpha: 0), base], 200, 200))

        // The target's own menu or popover above its window passes, and so
        // does the part of it that hangs off the window.
        let menu = [row(target, layer: 101, 450, 150, 150, 200), base]
        #expect(!refused(menu, 470, 200))
        #expect(!refused(menu, 550, 300))
        // Below the target's menu, another app's window still refuses outside it.
        #expect(refused([row(target, layer: 101, 450, 150, 150, 200), row(other, layer: 0, 0, 0, 800, 600), base], 300, 300))

        // Freefall's own windows: skipped only when they ignore mouse events.
        let overlay = [row(own, layer: 1000, 0, 0, 800, 600, number: 42), base]
        #expect(!refused(overlay, 200, 200, clickThrough: [42]))
        #expect(refused(overlay, 200, 200))
        #expect(refused(overlay, 200, 200, clickThrough: [41]))
        // The pill on a click-through overlay still blocks.
        #expect(refused(overlay, 200, 200, clickThrough: [42], takingClicks: [CGRect(x: 180, y: 180, width: 60, height: 40)]))
        #expect(!refused(overlay, 300, 300, clickThrough: [42], takingClicks: [CGRect(x: 180, y: 180, width: 60, height: 40)]))
        // A window number in the click-through set but owned by another app still blocks.
        #expect(refused([row(other, layer: 3, 150, 150, 100, 80, number: 42), base], 200, 200, clickThrough: [42]))
        // Nothing under the point (desktop): refused.
        #expect(refused([base], 50, 50))
    }

    /// End to end through the executor: a floating panel from another pid
    /// on layer 3 over the target posts nothing.
    @Test func driveRefusesClicksUnderAnotherAppsFloatingPanel() {
        let poster = RecordingPoster()
        let ex = Executor(mode: .drive, targetApp: "FixtureApp", poster: poster)
        let info = [row(600, layer: 3, 150, 150, 100, 80, name: "Slack"), row(0, layer: 24, 0, 0, 1000, 24, name: "Window Server"),
                    row(500, layer: 0, 100, 100, 400, 300, name: "FixtureApp")]
        ex.windowStack = { Executor.clickStack(info, target: 500, own: 700, ownClickThrough: [], ownTakingClicks: []) }
        let m = Mapping(shotW: 1000, shotH: 1000, display: DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 1000, heightPt: 1000, scale: 1))

        // The brain gets a fixed line; only the local note names the app on top.
        let covered = ex.execute(.click(x: 200, y: 200, button: .left, count: 1), mapping: m)
        #expect(!covered.ok && covered.error == "off_target_window: blocked by another app's window")
        #expect(covered.localNote == "Blocked by Slack")
        #expect(!"\(covered.observedJSON)".contains("Slack"))
        // The menu bar belongs to the Window Server, not the target.
        let menuBar = ex.execute(.click(x: 40, y: 10, button: .left, count: 1), mapping: m)
        #expect(menuBar.error == "off_target_window: blocked by another app's window")
        #expect(menuBar.localNote == "Blocked by Window Server")
        // A gap (no window under the point) has no blocker and no note.
        let gap = ex.execute(.click(x: 700, y: 500, button: .left, count: 1), mapping: m)
        #expect(gap.error?.hasPrefix("off_target_window: ") == true && !gap.error!.contains("blocked by"))
        #expect(gap.localNote == nil)
        #expect(poster.log.isEmpty && ex.held.isEmpty)
        #expect(ex.execute(.click(x: 400, y: 300, button: .left, count: 1), mapping: m).ok)
    }

    /// The blocker is the first window under the point, including
    /// Freefall's own pill, and a window without an owner name still reads.
    @Test func offTargetNamesTheFirstWindowUnderThePoint() {
        let info = [row(600, layer: 3, 150, 150, 100, 80, name: "Slack"), row(601, layer: 0, 120, 120, 300, 200, name: "Mail"),
                    row(602, layer: 0, 400, 380, 50, 50), row(500, layer: 0, 100, 100, 400, 300, name: "FixtureApp")]
        func blocker(_ x: Double, _ y: Double, pill: [CGRect] = []) -> String? {
            let stack = Executor.clickStack(info, target: 500, own: 700, ownClickThrough: [], ownTakingClicks: pill)
            return CaptureSource.offTarget([OSEvent(.mouseDown, x: x, y: y)], stack: stack, pointer: (0, 0))?.blocker?.owner
        }
        #expect(blocker(200, 200) == "Slack")  // Slack's panel is above Mail
        #expect(blocker(300, 300) == "Mail")
        #expect(blocker(200, 200, pill: [CGRect(x: 190, y: 190, width: 20, height: 20)]) == "Freefall")
        #expect(blocker(410, 390) == nil)  // a window with no owner name
        for owner in [nil, ""] as [String?] {
            let msg = Executor.offTarget(app: "FixtureApp", blocker: StackedWindow(x: 0, y: 0, w: 1, h: 1, isTarget: false, owner: owner))
            #expect(msg.error == "off_target_window: blocked by another app's window")
            #expect(msg.localNote == "Blocked by another window")
        }
    }

    /// The session logs the local note and never puts it in the result it
    /// sends: the result carries only `error` and `observed`.
    @MainActor @Test func localNoteIsLoggedNotSent() {
        let s = ClientSession(config: SessionConfig())
        var logged = [String]()
        s.events.log = { logged.append($0) }
        let cmd = WireCommand(cmdID: "c1", line: "click 1 1", frameSeq: nil, mode: "drive")
        var out = ExecOutcome(ok: false, error: "off_target_window: blocked by another app's window", via: "none")
        out.localNote = "Blocked by Slack"
        let wire = String(decoding: try! JSONEncoder().encode(s.commandResult(cmd, out)), as: UTF8.self)
        #expect(wire.contains("blocked by another app") && !wire.contains("Slack"))
        s.inFlight = cmd
        s.finish(cmd, out)
        #expect(logged.contains("cmd c1: Blocked by Slack"))
    }

    @Test func keychainInsertOnlyWhenMissing() {
        var inserts = 0
        func insert() -> OSStatus { inserts += 1; return errSecSuccess }
        #expect(!KeychainWrite.save(update: { errSecAuthFailed }, insert: insert))
        #expect(KeychainWrite.save(update: { errSecSuccess }, insert: insert))
        #expect(inserts == 0)
        #expect(KeychainWrite.save(update: { errSecItemNotFound }, insert: insert))
        #expect(inserts == 1)
    }

    @MainActor @Test func stopCancelsWaitAndQueue() async throws {
        let s = ClientSession(config: SessionConfig())
        var results = [String]()
        s.events.commandDone = { cmd, _ in results.append(cmd.cmd_id) }
        s.queue = [
            WireCommand(cmdID: "before", line: "wait 10", frameSeq: nil, mode: "dry-run"),
            WireCommand(cmdID: "after", line: "press a", frameSeq: nil, mode: "dry-run")
        ]
        s.pump()
        #expect(s.busy)
        s.userStop()
        try await Task.sleep(nanoseconds: 30_000_000)
        #expect(results.isEmpty)
        #expect(!s.busy && s.queue.isEmpty && s.inFlight == nil)
    }

    @Test func fenceRefusesOldTicketsOldGenerationsAndPauses() {
        let f = DispatchFence()
        let t = f.ticket
        #expect(f.refusal(ticket: t, generation: nil) == nil)  // not a Live command
        #expect(f.refusal(ticket: t, generation: 3) == "superseded")  // the brain named no generation yet
        f.update(LiveDispatch(generation: 3, paused: false))
        #expect(f.refusal(ticket: t, generation: 3) == nil)
        #expect(f.refusal(ticket: t, generation: 2) == "superseded")
        f.update(LiveDispatch(generation: 3, paused: true))
        #expect(f.refusal(ticket: t, generation: 3) == "paused")
        #expect(f.refusal(ticket: t, generation: nil) == nil)
        f.invalidate()
        #expect(f.refusal(ticket: t, generation: nil) == "superseded")
        f.update(LiveDispatch(generation: nil, paused: false))
        #expect(f.refusal(ticket: f.ticket, generation: 3) == "superseded")
    }

    /// The generation moves on after the command was queued behind a busy input queue.
    @MainActor @Test func liveCommandIsCheckedOnTheInputQueue() async throws {
        let s = ClientSession(config: SessionConfig())
        var errors = [String?]()
        s.events.commandDone = { _, out in errors.append(out.error) }
        s.fence.update(LiveDispatch(generation: 3, paused: false))
        s.work.async { Thread.sleep(forTimeInterval: 0.1) }
        s.queue = [WireCommand(cmdID: "old", line: "press a", mode: "dry-run", liveGeneration: 3)]
        s.pump()
        s.fence.update(LiveDispatch(generation: 4, paused: false))
        try await Task.sleep(nanoseconds: 200_000_000)
        s.queue = [WireCommand(cmdID: "new", line: "press a", mode: "dry-run", liveGeneration: 4)]
        s.pump()
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(errors == ["superseded", nil])
    }

    /// One nack for everybody. A Live brain also gets a result for each command that was cut off.
    @MainActor @Test(arguments: [(nil, 1), (3, 3)] as [(Int?, Int)])
    func interruptedLiveCommandsStillReport(generation: Int?, sent: Int) async throws {
        let s = ClientSession(config: SessionConfig())
        s.fence.update(LiveDispatch(generation: 3, paused: false))
        s.work.async { Thread.sleep(forTimeInterval: 0.1) }
        s.queue = ["running", "waiting"].map {
            WireCommand(cmdID: $0, line: "press a", mode: "dry-run", liveGeneration: generation)
        }
        s.pump()
        let before = s.connection.sentEvents
        s.userStop()
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(s.connection.sentEvents - before == sent)
        #expect(!s.busy && s.queue.isEmpty && s.inFlight == nil)
    }

    @Test func dryRunPlansButPostsNothing() {
        let rec = RecordingPoster()
        let ex = Executor(mode: .dryRun, poster: rec)
        let m = Mapping(shotW: 1280, shotH: 831, display: DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 1512, heightPt: 982, scale: 2))
        let out = ex.execute(.click(x: 640, y: 415, button: .left, count: 1), mapping: m)
        #expect(out.ok)
        #expect(out.via == "dry-run")
        #expect(out.planned.map(\.kind) == [.mouseMove, .mouseDown, .mouseUp])
        #expect(ex.postedCount == 0)
        #expect(out.cursor != nil)
        // the recorder saw the plan, nothing went to the OS
        #expect(rec.log.count == 3)
    }

    @Test func dryRunTracksAndReleasesHeldInput() {
        let ex = Executor(mode: .dryRun, poster: RecordingPoster())
        _ = ex.execute(.hold(key: "shift"), mapping: nil)
        _ = ex.execute(.holdMouse(button: .left), mapping: nil)
        #expect(ex.held.names == ["shift", "mouse_left"])
        let released = ex.releaseAll()
        #expect(released == ["shift", "mouse_left"])
        #expect(ex.held.isEmpty)
        #expect(ex.releaseAll().isEmpty)
    }

    @Test func pointerCommandWithoutFrameFails() {
        let ex = Executor(mode: .dryRun, poster: RecordingPoster())
        let out = ex.execute(.click(x: 1, y: 1, button: .left, count: 1), mapping: nil)
        #expect(!out.ok)
        #expect(out.error == "no_frame_mapping")
    }

    @Test func nonInputCommandsAreAcknowledgedAsNoop() {
        let ex = Executor(mode: .dryRun, poster: RecordingPoster())
        #expect(ex.execute(.say(text: "hi"), mapping: nil).via == "noop")
        #expect(ex.execute(.note(text: "x"), mapping: nil).ok)
    }

    // MARK: Input tap with synthetic events

    func event(_ type: CGEventType, key: UInt16? = nil, tag: Int64 = 0) -> CGEvent {
        let ev: CGEvent
        if let key {
            ev = CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: type == .keyDown)!
        } else {
            ev = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: CGPoint(x: 10, y: 10), mouseButton: .left)!
        }
        ev.setIntegerValueField(.eventSourceUserData, value: tag)
        return ev
    }

    @Test func tapReducesSyntheticEvents() {
        let k = UserInputTap.observe(.keyDown, event(.keyDown, key: 53), time: 1)
        #expect(k?.kind == .keyDown)
        #expect(k?.keyCode == 53)
        let m = UserInputTap.observe(.leftMouseDown, event(.leftMouseDown), time: 2)
        #expect(m?.kind == .mouseDown)
        #expect(m?.isOurs == false)
        let ours = UserInputTap.observe(.leftMouseDown, event(.leftMouseDown, tag: Freefall.eventTag), time: 3)
        #expect(ours?.isOurs == true)
        #expect(UserInputTap.observe(.tapDisabledByTimeout, event(.leftMouseDown), time: 4) == nil)
    }

    @Test func tapInterruptsWhileBusyAndEscTwiceKills() {
        let tap = UserInputTap(clock: SessionClock())
        var busy = true
        tap.agentBusy = { busy }
        var seen: [InputArbiter.Decision] = []
        tap.onDecision = { d, _ in seen.append(d) }
        // our own click: ignored
        tap.handle(UserInputTap.observe(.leftMouseDown, event(.leftMouseDown, tag: Freefall.eventTag), time: 1)!)
        // user's click while busy: interrupt
        tap.handle(UserInputTap.observe(.leftMouseDown, event(.leftMouseDown), time: 1.1)!)
        busy = false
        // Esc twice within 1 s while idle: kill
        tap.handle(UserInputTap.observe(.keyDown, event(.keyDown, key: 53), time: 2.0)!)
        tap.handle(UserInputTap.observe(.keyDown, event(.keyDown, key: 53), time: 2.5)!)
        #expect(seen == [.interrupt, .killAll])
    }

    // MARK: Audio with generated buffers

    func sine(_ freq: Double, rate: Double, seconds: Double, amp: Float) -> AVAudioPCMBuffer {
        let fmt = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
        let n = AVAudioFrameCount(rate * seconds)
        let b = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: n)!
        b.frameLength = n
        for ch in 0..<2 {
            let p = b.floatChannelData![ch]
            for i in 0..<Int(n) { p[i] = amp * Float(sin(2 * .pi * freq * Double(i) / rate)) }
        }
        return b
    }

    @Test func convertsTo24kMonoPCM16() {
        let buf = sine(440, rate: 48_000, seconds: 0.5, amp: 0.5)
        let conv = PCMConverter(from: buf.format)!
        let out = conv.convert(buf)
        // 0.5 s at 24 kHz; the resampler keeps a short tail (< 80 ms) for the next buffer
        #expect(out.count > 12_000 - 1_920 && out.count <= 12_000)
        let next = conv.convert(buf)
        #expect(abs(out.count + next.count - 24_000) < 1_920)
        let peak = out.map { abs(Int($0)) }.max() ?? 0
        #expect(peak > 14_000 && peak < 18_000)  // 0.5 full scale ~ 16384
    }

    @Test func chunksAre40msLittleEndian() {
        var c = PCMChunker(chunkMs: 40)
        #expect(c.samplesPerChunk == 960)
        let chunks = c.push([Int16](repeating: 0x0102, count: 2000))
        #expect(chunks.count == 2)
        #expect(chunks[0].count == 1920)
        #expect(chunks[0][0] == 0x02 && chunks[0][1] == 0x01)
        #expect(c.flush()?.count == 160)
        #expect(c.flush() == nil)
    }

    @Test func levelFollowsLoudness() {
        #expect(AudioLevel.level([Int16](repeating: 0, count: 100)) == 0)
        let loud = (0..<480).map { Int16(16000 * sin(Double($0) / 3)) }
        let quiet = loud.map { $0 / 100 }
        #expect(AudioLevel.level(loud) > 0.8)
        #expect(AudioLevel.level(quiet) < AudioLevel.level(loud))
    }

    @Test func micStreamerHandlesGeneratedBuffersWithoutTheMic() {
        let mic = MicStreamer()
        var chunks = 0
        var level = 0.0
        mic.onChunk = { _ in chunks += 1 }
        mic.onLevel = { level = $0 }
        mic.handle(sine(220, rate: 44_100, seconds: 0.2, amp: 0.3))
        #expect(chunks == 4 || chunks == 5)  // 200 ms / 40 ms
        #expect(level > 0.5)
        #expect(!mic.running)
    }

    // MARK: Frame gate

    @Test func frameGateFindsChangedRegion() {
        var gate = FrameGate()
        let w = 64, h = 40
        var pixels = [UInt8](repeating: 128, count: w * h * 4)
        func grid() -> [UInt8] { pixels.withUnsafeBytes { FrameGate.grid(bytes: $0.baseAddress!, width: w, height: h, bytesPerRow: w * 4) } }
        #expect(gate.feed(grid(), width: 1280, height: 800) == [0, 0, 1280, 800])  // first frame: all
        #expect(gate.feed(grid(), width: 1280, height: 800) == nil)  // unchanged
        // paint the bottom-right quarter white
        for y in 20..<40 { for x in 32..<64 { let o = (y * w + x) * 4; pixels[o] = 255; pixels[o + 1] = 255; pixels[o + 2] = 255 } }
        let r = gate.feed(grid(), width: 1280, height: 800)
        #expect(r != nil)
        #expect(r![0] >= 600 && r![1] >= 380)
    }

    @Test func frameGateSeesAFewTypedCharacters() {
        // An 872 x 576 crop; three dark 2 px strokes (about one typed word in
        // a field) must register, and only near where they were drawn.
        let w = 872, h = 576
        var gate = FrameGate()
        var pixels = [UInt8](repeating: 240, count: w * h * 4)
        func grid() -> [UInt8] { pixels.withUnsafeBytes { FrameGate.grid(bytes: $0.baseAddress!, width: w, height: h, bytesPerRow: w * 4) } }
        _ = gate.feed(grid(), width: w, height: h)
        #expect(gate.feed(grid(), width: w, height: h) == nil)
        for stroke in 0..<3 {
            for y in 130..<150 { for x in (60 + stroke * 8)..<(62 + stroke * 8) { let o = (y * w + x) * 4; pixels[o] = 20; pixels[o + 1] = 20; pixels[o + 2] = 20 } }
        }
        let r = gate.feed(grid(), width: w, height: h)
        #expect(r != nil)
        // Overlaps the strokes (some 2 px strokes fall between sample points) and stays small.
        if let r { #expect(r[0] <= 78 && r[0] + r[2] >= 60 && r[1] <= 150 && r[1] + r[3] >= 130 && r[2] < 60 && r[3] < 40) }
    }

    @Test func cropRegionMapsCommandsBackToTheScreen() {
        // A frame cropped to an app window at (1044, 662) pt, 436 x 288 pt, 2x.
        let region = DisplayGeometry(id: 1, x: 1044, y: 662, widthPt: 436, heightPt: 288, scale: 2)
        let m = Mapping(shotW: 872, shotH: 576, display: region)
        let g = m.toGlobal(361, 220)
        #expect(abs(g.x - 1224.75) < 0.2 && abs(g.y - 772.25) < 0.2)
        let s = m.toShot(1224.75, 772.25)
        #expect(s?.x == 361 && s?.y == 220)
        #expect(m.toShot(10, 10) == nil)  // outside the crop
    }

    // MARK: Overlay math

    @Test func flightArcsUpAndLandsOnTarget() {
        let s = CGPoint(x: 100, y: 500), t = CGPoint(x: 700, y: 500)
        let f = Flight.plan(from: s, to: t, at: 0)
        #expect(f.control.y < 500)  // over, never under
        #expect(f.duration >= 0.55 && f.duration <= 1.2)
        let end = f.pose(at: f.duration)
        #expect(abs(end.point.x - 700) < 0.01 && abs(end.point.y - 500) < 0.01)
        let mid = f.pose(at: f.duration / 2)
        #expect(mid.point.y < 500)
        #expect(abs(mid.scale - 1.12) < 0.01)
        #expect(abs(mid.tilt) <= Theme.Buddy.maxTilt)
        #expect(!f.trail(at: f.duration / 2).isEmpty)
        #expect(f.trail(at: f.duration + 0.1).isEmpty)
        // also arcs up when flying right-to-left
        #expect(Flight.plan(from: t, to: s, at: 0).control.y < 500)
    }

    @Test func labelsMapToBuddyStates() {
        #expect(BuddyState(label: "Listening") == .listening)
        #expect(BuddyState(label: "Waiting for you") == .waiting)
        #expect(BuddyState(label: "Paused") == .paused)
        #expect(BuddyState(label: "whatever") == .idle)
    }

    @Test func confirmationCountsDownPausesOnHoverAndTimesOutToNo() {
        let m = BuddyModel()
        var answer: Bool?
        m.onConfirm = { _, ok in answer = ok }
        m.requestConfirm(id: "c1", summary: "Press Search", countdown: 3)
        let start = m.confirm!.start
        #expect(abs(m.confirm!.remaining(at: start + 1) - 2) < 0.01)
        var c = m.confirm!
        c.hoverStart = start + 1
        #expect(abs(c.remaining(at: start + 2.5) - 2) < 0.01)  // paused while hovered
        m.advance(pointer: .zero, now: start + 3.5)
        #expect(answer == false)  // time-out means no
        #expect(m.confirm == nil)
    }

    @Test func bubbleTypesOnThenFades() {
        let b = BuddyModel.Bubble(text: "Found Jev. One result.", style: .say, start: 0)
        #expect(b.text.prefix(b.visible(at: -0.1)).isEmpty)
        #expect(b.visible(at: 0) == 0)
        #expect(b.visible(at: .nan) == 0)
        #expect(b.visible(at: .infinity) == b.text.count)
        #expect(b.visible(at: 0.1) < b.text.count)
        #expect(b.visible(at: 1.0) == b.text.count)
        #expect(b.opacity(at: 1.0) == 1)
        #expect(b.expired(at: 10))
    }

    @Test func keyboardLayoutResolvesNamedKeysToFixedCodes() {
        #expect(KeyboardLayout.shared.resolve("return") == 36)
        #expect(KeyboardLayout.shared.resolve("escape") == 53)
        // character keys resolve through the live layout to some code that types them
        if let a = KeyboardLayout.shared.resolve("a") { #expect(a < 128) }
    }

    @Test func keyboardLayoutBuildsCharacterKeysOffTheMainThread() async {
        // Executor resolves keys on its own queue. Carbon's input-source calls
        // assert the main thread and kill the app when called from there.
        let layout = KeyboardLayout()
        let code = await withCheckedContinuation { (cont: CheckedContinuation<UInt16?, Never>) in
            DispatchQueue.global(qos: .userInitiated).async {
                cont.resume(returning: layout.resolve("a"))
            }
        }
        #expect(code != nil && code! < 128)
    }
}

@Test func liveAppLaunchRespectsTarget() {
    let dia = "company.thebrowser.dia"
    #expect(LiveAppLauncher.allowed("Dia", bundle: dia, target: dia))
    #expect(LiveAppLauncher.allowed("Dia", bundle: dia, target: "dia"))
    #expect(LiveAppLauncher.allowed("Music", bundle: "com.apple.Music", target: nil))
    #expect(!LiveAppLauncher.allowed("Music", bundle: "com.apple.Music", target: dia))
    #expect(!LiveAppLauncher.allowed("/tmp/Dia", bundle: dia, target: nil))
    #expect(!LiveAppLauncher.allowed("https://example.org", bundle: dia, target: nil))
}

@Test func browserNavigationRejectsChatAndPageTextFields() {
    let dia = "company.thebrowser.dia"
    #expect(InputFocus.addressField(bundle: dia, identifier: "commandBarTextField", label: ""))
    #expect(InputFocus.addressField(bundle: dia, identifier: "navigationBarAssistantBarTextField", label: ""))
    #expect(!InputFocus.addressField(bundle: dia, identifier: "message", label: "Address bar"))
    #expect(!InputFocus.addressField(bundle: "com.openai.chat", identifier: "commandBarTextField", label: ""))
    #expect(!InputFocus().permits(.type(text: "https://youtube.com"), executor: Executor(mode: .dryRun)))
}

@Test func foregroundProofRequiresSameVisibleWindowOnCapturedDisplay() {
    let display = CGRect(x: 0, y: 0, width: 1200, height: 900)
    let window = CGRect(x: 20, y: 80, width: 800, height: 600)
    func verified(_ pid: pid_t, _ rect: CGRect, _ visible: [CGRect]) -> Bool {
        ClientSession.visibleFocus(expected: 42, focused: pid, window: rect, display: display, visible: visible)
    }
    #expect(verified(42, window, [window]))
    #expect(!verified(43, window, [window]))
    #expect(!verified(42, window, []))
    #expect(!verified(42, window, [window.offsetBy(dx: 500, dy: 0)]))
    let other = window.offsetBy(dx: 1200, dy: 0)
    #expect(!verified(42, other, [other]))
}

@Test func spokenAppNameMatchesDisplaySpacingAndBundleSuffixOnly() {
    #expect(LiveAppLauncher.nameKey(" Free Fall.app ") == "freefall")
    #expect(LiveAppLauncher.nameKey("Text Edit") == LiveAppLauncher.nameKey("TextEdit.app"))
    #expect(LiveAppLauncher.nameKey("Dia Beta") != LiveAppLauncher.nameKey("Dia"))
    #expect(LiveAppLauncher.nameKey("a/b") != LiveAppLauncher.nameKey("ab"))
}
