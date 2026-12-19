import AppKit
import Foundation
import FreefallCore

public struct SessionConfig {
    public var brainURL = URL(string: Freefall.defaultBrainURL)!
    public var mode: InputMode = .dryRun
    public var driveConsent = false
    public var targetApp: String?
    public var capture = CaptureOptions()
    public var captureEnabled = true
    /// Without an overlay (freefall-client), confirmations are answered by this policy.
    public var autoConfirm: Bool? = nil
    public var staleMs: Double = 1500
    public var flyBeforeActing = true
    /// Stop a running command when the user touches the mouse or keyboard.
    /// nil = by mode: on for drive and dry-run, off for background (the user
    /// keeps working while Freefall acts inside another app; Esc twice still
    /// stops everything).
    public var interruptOnUserInput: Bool? = nil
    public var interruptsOnInput: Bool { interruptOnUserInput ?? (mode != .background) }
    /// Live mode: play the agent's voice (brain -> client PCM). Off for freefall-client.
    public var speakLive = false
    public init() {}
}

/// What the UI (or freefall-client) hears about. All callbacks run on the main queue.
public struct SessionEvents {
    public var log: (String) -> Void = { _ in }
    public var connected: (SessionCreated) -> Void = { _ in }
    public var disconnected: (String) -> Void = { _ in }
    public var label: (LabelUpdated) -> Void = { _ in }
    public var task: (TaskUpdated) -> Void = { _ in }
    public var clock: (ClockReport) -> Void = { _ in }
    public var say: (String) -> Void = { _ in }
    public var error: (ErrorEvent) -> Void = { _ in }
    public var commandDone: (WireCommand, ExecOutcome) -> Void = { _, _ in }
    public var safety: (SafetyEvent, Bool) -> Void = { _, _ in }  // (event, finished)
    public var frame: (CapturedFrame) -> Void = { _ in }
    public var liveState: (LiveState) -> Void = { _ in }
    public var liveTranscript: (LiveTranscript) -> Void = { _ in }
    public var liveActivity: (LiveActivity) -> Void = { _ in }
    public var axQuery: (AXQuery, Int, Double) -> Void = { _, _, _ in }  // (query, elements, ms)
    public init() {}
}

/// The client half of PROTOCOL.md: streams frames up, runs commands down,
/// acknowledges every line, NACKs on user input, releases held input on stop.
public final class ClientSession {
    public let config: SessionConfig
    public var events = SessionEvents()
    public let clock = SessionClock()
    public let executor: Executor
    public let connection: BrainConnection
    public let overlay: OverlayController?
    public private(set) var sessionID: String?
    public private(set) var busy = false
    public private(set) var stopped = false
    var capturer: ScreenCapturer?
    var tap: UserInputTap?
    var history: FrameHistory
    var frames: [UInt32: Mapping] = [:]
    var latest: Mapping?
    private let simulation = Executor(mode: .dryRun)
    let fence = DispatchFence()
    /// The command in flight that is already on the input queue: only its result says what happened.
    private var started: String?

    func backend(for command: WireCommand) -> Executor? {
        guard !stopped else { return nil }
        if command.mode == InputMode.dryRun.rawValue { return simulation }
        guard command.mode == config.mode.rawValue,
              config.mode != .drive || config.driveConsent else { return nil }
        return executor
    }

    var queue: [WireCommand] = []
    var inFlight: WireCommand?
    let work = DispatchQueue(label: "freefall.exec")
    let axWork = DispatchQueue(label: "freefall.ax")
    public private(set) var live: LiveState?
    lazy var voice = VoicePlayer()
    var lastState: ClientState?
    var stateTimer: Timer?

    public init(config: SessionConfig, overlay: OverlayController? = nil) {
        self.config = config
        self.overlay = overlay
        executor = Executor(mode: config.mode, targetApp: config.targetApp, clock: clock)
        simulation.targetApp = config.targetApp  // element commands check the target even in dry-run
        connection = BrainConnection(url: config.brainURL)
        history = FrameHistory(staleMs: config.staleMs)
    }

    // MARK: - Lifecycle

    public func start() {
        connection.onOpen = { [weak self] in self?.opened() }
        connection.onEvent = { [weak self] in self?.handle($0) }
        connection.onMedia = { [weak self] m in
            guard let self, m.kind == .voice, self.config.speakLive, !self.stopped else { return }
            self.voice.play(m.payload)
        }
        connection.onClose = { [weak self] why in
            guard let self else { return }
            self.events.disconnected(why)
            self.close()
        }
        // Connect only after the takeover tap is installed in drive mode.
        let t = UserInputTap(clock: clock)
        let interrupts = config.interruptsOnInput
        t.agentBusy = { [weak self] in
            guard let self, interrupts else { return false }
            return self.busy || !self.executor.held.isEmpty
        }
        t.onDecision = { [weak self] d, _ in
            DispatchQueue.main.async { self?.userInput(d) }
        }
        if !t.start() {
            if config.mode == .drive {
                events.disconnected("Drive requires Input Monitoring")
                return
            }
            events.log("input tap unavailable; user takeover detection is off")
        }
        tap = t
        connection.connect()
        overlay?.model.onStop = { [weak self] in self?.userStop() }
        overlay?.model.onConfirm = { [weak self] id, ok in
            self?.send(EventType.confirmReply, ConfirmReply(confirmID: id, approved: ok))
        }
        installCrashRelease()
    }

    public func close() {
        stopped = true
        stopHearing()
        restoreLiveFocus()
        connection.onEvent = nil
        connection.onOpen = nil
        connection.onClose = nil
        halt(nack: nil)
        appObservers.forEach { NSWorkspace.shared.notificationCenter.removeObserver($0) }
        appObservers.removeAll()
        capturing = true  // no more retries
        capturer?.stop()
        tap?.stop()
        stateTimer?.invalidate()
        connection.close()
    }

    func opened() {
        let displays = Displays.all().map(Displays.info)
        let create = SessionCreate(displays: displays, mode: config.mode, inputBackend: executor.inputBackend, targetApp: config.targetApp)
        var data = (try? JSONValue.from(create)) ?? [:]
        if case .object(var o) = data {
            o["drive_consent"] = .bool(config.driveConsent)
            data = .object(o)
        }
        connection.send(Envelope(type: EventType.sessionCreate, ts: clock.now(), data: data))
        events.log("connected to brain, mode \(config.mode.rawValue)")
        if config.captureEnabled { startCapture() }
        stateTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in self?.publishState() }
    }

    // ScreenCapturer restarts at frame 1 after a target relaunch. The wire
    // sequence belongs to the entire connection, including capture retries.
    private var captureGeneration = UUID()
    private var wireFrame: UInt32 = 0

    func startCapture(retries: Int = 2) {
        let generation = UUID()
        captureGeneration = generation
        let c = ScreenCapturer(options: configCapture(), clock: clock) { [weak self] f in
            DispatchQueue.main.async {
                guard let self, self.captureGeneration == generation else { return }
                self.sendFrame(f)
            }
        }
        c.onLog = { [weak self] m in DispatchQueue.main.async { self?.events.log(m) } }
        c.onError = { [weak self] e in
            DispatchQueue.main.async {
                guard let self, self.captureGeneration == generation else { return }
                self.events.log(e)
                if e.hasPrefix("capture stopped:") {
                    self.capturing = false
                    guard retries > 0, e.contains("connection being interrupted") else { return }
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                        guard let self, self.connection.isOpen, !self.capturing,
                              self.captureGeneration == generation else { return }
                        self.capturer?.stop()
                        self.startCapture(retries: retries - 1)
                    }
                }
            }
        }
        capturer = c
        capturing = true
        Task {
            do { try await c.start() } catch {
                await MainActor.run {
                    guard self.captureGeneration == generation else { return }
                    self.capturing = false
                    self.events.log("capture failed: \(error.localizedDescription)")
                }
            }
        }
        watchTargetApp()
    }

    /// False when target-app capture refused (app not on screen yet) or the
    /// bound process exited.
    var capturing = false
    var appObservers: [NSObjectProtocol] = []

    /// With a target app: when it launches (or relaunches) after the session
    /// started, or the user switches Space, try capture again. Each start()
    /// binds to the new process instance (pid + start time) from scratch.
    func watchTargetApp() {
        guard config.targetApp != nil, appObservers.isEmpty else { return }
        let ws = NSWorkspace.shared.notificationCenter
        let retry: (Notification) -> Void = { [weak self] _ in
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                guard let self, self.connection.isOpen, !self.capturing else { return }
                self.capturer?.stop()
                self.events.log("capture: retrying target app")
                self.startCapture()
            }
        }
        appObservers = [
            ws.addObserver(forName: NSWorkspace.didLaunchApplicationNotification, object: nil, queue: .main, using: retry),
            ws.addObserver(forName: NSWorkspace.activeSpaceDidChangeNotification, object: nil, queue: .main, using: retry),
        ]
    }

    func configCapture() -> CaptureOptions {
        var o = config.capture
        if o.targetApp == nil { o.targetApp = config.targetApp }
        return o
    }

    // MARK: - Outgoing

    func send<T: Encodable>(_ type: String, _ payload: T) {
        guard let data = try? JSONValue.from(payload) else { return }
        connection.send(Envelope(type: type, session: sessionID, ts: clock.now(), data: data))
    }

    public func resumeInput() {
        stopped = false
        tap?.resetKillSwitch()
    }

    public func sendText(_ text: String) {
        resumeInput()
        send(EventType.inputTextAppend, ["text": text])
    }

    private var soundListener: SoundListener?
    private var soundToken: String?

    private func watchSound(_ token: String?) {
        soundListener = nil
        soundToken = nil
        guard let token, !token.isEmpty, !stopped, live?.provider?.hasPrefix("local:") == true else { return }
        soundToken = token
        do {
            soundListener = try SoundListener { [weak self] label, confidence, time in
                DispatchQueue.main.async {
                    guard let self, self.soundToken == token else { return }
                    self.send("live.sound", ["token": token, "label": label,
                                              "confidence": String(confidence), "time": String(time)])
                }
            }
            send("live.sound", ["token": token, "label": "ready"])
        } catch {
            send("live.sound", ["token": token, "label": "failed"])
            soundToken = nil
        }
    }

    // MARK: the target app's sound (live.playback)

    /// The app whose sound the user allowed in Settings. The brain cannot widen this.
    public var playbackApp: String? {
        didSet { if playbackApp != oldValue { endPlayback(.stopped) } }
    }
    private(set) var playback: PlaybackCapture?
    private var playbackID: String?
    private var playbackSeq: UInt32 = 1
    var openPlayback: (PlaybackCapture) async throws -> Void = { try await $0.start() }  // replaced by tests

    private func hearApp(_ r: LivePlayback) {
        guard r.on else {
            if r.id == playbackID { endPlayback(nil) }
            return
        }
        endPlayback(nil)
        guard !stopped, live?.provider?.hasPrefix("local:") == true, let app = r.app, app == config.targetApp, app == playbackApp,
              BrainLaunch.localEndpoint(config.brainURL.absoluteString) != nil else {
            send(EventType.livePlayback, LivePlaybackState(id: r.id, state: "ended", reason: "notAllowed"))
            return
        }
        playbackID = r.id
        Task { @MainActor [weak self] in
            // Screen capture binds the process. Right after a connect it may not have done so yet.
            for _ in 0..<50 where self?.playbackID == r.id && self?.capturer?.bound == nil {
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
            guard let self, self.playbackID == r.id else { return }
            guard let target = self.capturer?.bound else { return self.endPlayback(.targetLost) }
            let c = PlaybackCapture(target: target, clock: self.clock, firstSeq: self.playbackSeq)
            c.onChunk = { [weak self] chunk in
                DispatchQueue.main.async {
                    guard let self, self.playbackID == r.id else { return }
                    self.connection.send(media: MediaFrame(kind: .playback, ts: chunk.ts, seq: chunk.seq, payload: chunk.pcm))
                }
            }
            c.onEnd = { [weak self] why in
                DispatchQueue.main.async { if self?.playbackID == r.id { self?.endPlayback(why) } }
            }
            self.playback = c
            do {
                try await self.openPlayback(c)
                guard self.playbackID == r.id else { return }
                self.send(EventType.livePlayback, LivePlaybackState(id: r.id, state: "on"))
            } catch {
                if self.playbackID == r.id { self.endPlayback(error as? PlaybackEnd ?? .streamFailed) }
            }
        }
    }

    /// Nothing is captured or sent after this. `why` is for the brain, unless it asked for the end itself.
    private func endPlayback(_ why: PlaybackEnd?) {
        guard let id = playbackID else { return }
        playbackID = nil
        if let c = playback {
            c.stop()
            playbackSeq = c.nextSeq &+ 1  // skip one: the next capture does not continue this one
        }
        playback = nil
        if let why { send(EventType.livePlayback, LivePlaybackState(id: id, state: "ended", reason: why.rawValue)) }
    }

    /// Every way to stop Live ends here: no sound cue listener and no app audio is left.
    private func stopHearing() {
        watchSound(nil)
        endPlayback(.stopped)
    }

    public func sendAudio(_ chunk: Data, seq: UInt32) {
        soundListener?.feed(chunk)
        connection.send(media: micFrame(chunk, seq: seq))
    }

    /// The stamp is the time of sending, so it comes after the chunk's last sample. The brain relies on that.
    func micFrame(_ chunk: Data, seq: UInt32) -> MediaFrame {
        MediaFrame(kind: .pcm16, ts: clock.now(), seq: seq, payload: chunk)
    }

    public func endAudio(cancel: Bool = false) {
        send(EventType.inputAudioEnd, ["cancel": cancel])
    }

    public func taskAction(_ type: String, id: String) { send(type, ["task_id": id]) }

    /// Start the always-on live session (voice + screen). Audio then goes to
    /// the live model continuously via `sendAudio`; no `endAudio` needed.
    public func startLive(provider: String? = nil) {
        stopped = false
        tap?.resetKillSwitch()
        send(EventType.liveStart, LiveStart(provider: provider))
    }

    public func stopLive() {
        stopHearing()
        send(EventType.liveStop, [String: String]())
        voice.flush()
    }

    func answerAX(_ q: AXQuery) {
        // A session with a target app answers about that target only (the
        // process the capture is bound to); the query's own `app` is ignored.
        let target = config.targetApp ?? q.app
        let bound = config.targetApp != nil ? capturer?.bound : nil
        let mapping = latest
        let t0 = Date()
        axWork.async { [weak self] in
            let app = AXSearch.app(target: target, bound: bound)
            let ((name, els), window) = AXSearch.inFrontWindow(of: app) {
                q.elements == false ? (app?.localizedName, []) : AXSearch.elements(of: app, mapping: mapping)
            }
            let wins = AXSearch.windowRects(of: app, mapping: mapping)
            DispatchQueue.main.async {
                guard let self else { return }
                self.send(EventType.axResult, AXResult(queryID: q.query_id, app: name, elements: els, windows: wins,
                                                          frame: mapping.map { [$0.shotW, $0.shotH] }, windowID: window))
                self.events.axQuery(q, els.count, Date().timeIntervalSince(t0) * 1000)
            }
        }
    }

    func sendFrame(_ captured: CapturedFrame) {
        guard connection.isOpen else { return }
        var f = captured
        wireFrame &+= 1
        f.seq = wireFrame
        connection.send(media: MediaFrame(kind: .jpeg, ts: f.ts, seq: f.seq, payload: f.jpeg))
        send(EventType.mediaFrameMeta, f.meta)
        history.record(seq: f.seq, ts: f.ts, changedRect: f.changedRect)
        frames[f.seq] = f.mapping
        if config.mode == .drive { frameOwners[f.seq] = Apps.frontmost }
        if frames.count > 64, let oldest = frames.keys.min() {
            frames[oldest] = nil
            frameOwners[oldest] = nil
        }
        latest = f.mapping
        events.frame(f)
        refreshElements(seq: f.seq, mapping: f.mapping)
    }

    // MARK: element tables (ax.elements)

    var tables = ElementTableStore<AXNode>()
    var lastTable: (id: String, entries: [ElementEntry<AXNode>], size: [Int])?
    var readingElements = false
    var pendingElements: (seq: UInt32, mapping: Mapping)?
    public private(set) var elementReads: [Double] = []  // ms per table read, for logs and benches

    /// After each frame, read the target app's element table for it and send
    /// it when it changed (else a short `unchanged` note, so the brain knows
    /// the table it has still holds for this frame). Only with a target app
    /// the capture is bound to: then the table holds that app's elements and
    /// nothing else. One read at a time; the newest frame waiting goes next.
    func refreshElements(seq: UInt32, mapping: Mapping) {
        guard config.targetApp != nil, let bound = capturer?.bound, !stopped else { return }
        if readingElements {
            pendingElements = (seq, mapping)
            return
        }
        readingElements = true
        let target = config.targetApp
        axWork.async { [weak self] in
            let t0 = Date()
            let app = AXSearch.app(target: target, bound: bound)
            let ((entries, truncated), window) = AXSearch.inFrontWindow(of: app) { ElementReader.table(of: app, mapping: mapping) }
            let ms = Date().timeIntervalSince(t0) * 1000
            DispatchQueue.main.async {
                guard let self else { return }
                self.readingElements = false
                self.elementReads.append(ms)
                if self.elementReads.count > 200 { self.elementReads.removeFirst(100) }
                self.publishTable(seq: seq, mapping: mapping, entries: entries, truncated: truncated, window: window)
                if let next = self.pendingElements {
                    self.pendingElements = nil
                    self.refreshElements(seq: next.seq, mapping: next.mapping)
                }
            }
        }
    }

    func publishTable(seq: UInt32, mapping: Mapping, entries: [ElementEntry<AXNode>], truncated: Bool, window: Int) {
        guard connection.isOpen else { return }
        let size = [mapping.shotW, mapping.shotH]
        if let last = lastTable, last.size == size, ElementOrdering.sameTable(last.entries, entries) {
            send(EventType.axElements, AXElements(table: last.id, frameSeq: seq, frame: size, elements: nil, unchanged: true,
                                                  windowID: window))
            return
        }
        let id = tables.add(entries)
        lastTable = (id, entries, size)
        send(EventType.axElements, AXElements(table: id, frameSeq: seq, frame: size, elements: entries.map(\.info),
                                              truncated: truncated ? true : nil, windowID: window))
    }

    /// The frontmost app name the brain may see (it goes into the planner's
    /// context): with a target app, only the target's own name, never
    /// another app's.
    static func reportedFrontmost(name: String?, pid: pid_t?, hasTarget: Bool, targetPID: pid_t?) -> String? {
        guard hasTarget else { return name }
        guard let pid, let targetPID, pid == targetPID else { return nil }
        return name
    }

    func publishState() {
        let front = Apps.frontmost
        let p = Displays.pointer
        guard !busy else { return }
        let targetPID = config.targetApp.flatMap { t in capturer?.bound?.pid ?? ScreenCapturer.targetProcess(t)?.processIdentifier }
        let frontName = Self.reportedFrontmost(name: front?.localizedName, pid: front?.processIdentifier,
                                               hasTarget: config.targetApp != nil, targetPID: targetPID)
        let s = ClientState(held: executor.held.names, frontmostApp: frontName, pointerX: p.x.rounded(), pointerY: p.y.rounded())
        // Only on change, and the pointer only coarsely, to keep traffic low.
        var coarse = s
        coarse.pointer = .init(x: (p.x / 50).rounded() * 50, y: (p.y / 50).rounded() * 50)
        guard coarse != lastState else { return }
        lastState = coarse
        var data = (try? JSONValue.from(s)) ?? [:]
        if case .object(var o) = data {
            o["drive_consent"] = .bool(config.driveConsent)
            data = .object(o)
        }
        connection.send(Envelope(type: EventType.clientState, session: sessionID, ts: clock.now(), data: data))
    }

    private let inputFocus = InputFocus()
    private var frameOwners: [UInt32: NSRunningApplication] = [:]
    private var expectedApp: NSRunningApplication?
    var returnApp: NSRunningApplication?
    var liveBrowser: NSRunningApplication?
    var activate: (NSRunningApplication) -> Bool = { $0.activate(options: []) }

    private var launching: Task<Void, Never>?

    static func visibleFocus(expected: pid_t, focused: pid_t, window: CGRect,
                             display: CGRect, visible: [CGRect]) -> Bool {
        guard expected > 0, expected == focused, !window.isEmpty,
              display.contains(CGPoint(x: window.midX, y: window.midY)) else { return false }
        return visible.contains { bounds in
            let overlap = bounds.intersection(window)
            return !overlap.isNull && overlap.width * overlap.height >= 0.9 * window.width * window.height
        }
    }

    private func verifyLiveWindow(_ key: String, submit: Bool) {
        func reply(_ status: String) {
            send("live.focusResult", ["query_id": key, "status": status])
        }
        guard !stopped, live?.provider?.hasPrefix("local:") == true, config.mode == .drive,
              let app = expectedApp, Apps.frontmost == app, !app.isTerminated else {
            reply("focus_changed")
            return
        }
        let pid = app.processIdentifier
        let display = CGDisplayBounds(config.capture.displayID)
        work.async { [weak self] in
            let fieldMatches = !submit || self?.inputFocus.matchesPendingURL(pid: pid) == true
            let window = AXNode.application(pid: pid).node(kAXFocusedWindowAttribute)
            let visible = ScreenCapturer.windowBounds(pid: pid).map { CGRect(x: $0.x, y: $0.y, width: $0.w, height: $0.h) }
            let verified = Self.visibleFocus(expected: pid, focused: window?.pid ?? 0,
                                              window: window?.frame ?? .zero, display: display, visible: visible)
            DispatchQueue.main.async {
                guard let self else { return }
                let ok = fieldMatches && verified && !self.stopped && self.expectedApp == app && Apps.frontmost == app && !app.isTerminated
                self.send("live.focusResult", ["query_id": key, "status": ok ? (submit ? "url_matched" : "visible_focused") : "unverified"])
            }
        }
    }

    private func openLiveApp(_ name: String, query: String, restore: Bool) {
        func reply(_ status: String) {
            send("live.appResult", ["query_id": query, "status": status])
        }
        guard !stopped else { reply("session stopped"); return }
        guard live?.provider?.hasPrefix("local:") == true else { reply("local Live required"); return }
        guard config.mode == .background || (config.mode == .drive && config.driveConsent)
        else { reply("input mode does not permit launching apps"); return }
        guard launching == nil else { reply("another app is opening"); return }
        guard let (url, id, item) = LiveAppLauncher.resolve(name.trimmingCharacters(in: .whitespaces), target: config.targetApp)
        else { reply(config.targetApp == nil ? "app not found" : "app not found or outside selected target"); return }
        let previous = Apps.frontmost
        launching = Task { @MainActor [weak self] in
            guard let self else { return }
            defer { self.launching = nil }
            guard !Task.isCancelled else { return }
            var method = "already_front"
            if previous?.bundleIdentifier != id {
                if item?.perform(kAXPressAction) == true {
                    method = "dock"
                } else {
                    method = "launch"
                    do {
                        _ = try await NSWorkspace.shared.openApplication(at: url, configuration: .init())
                    } catch { reply("launch_failed"); return }
                }
            }
            for _ in 0..<70 {
                guard !Task.isCancelled else { return }
                if let app = Apps.frontmost, app.bundleIdentifier == id {
                    self.expectedApp = app
                    if restore, previous != app, self.returnApp == nil {
                        self.returnApp = previous
                        self.liveBrowser = app
                    }
                    if self.config.targetApp != nil, !self.capturing, self.connection.isOpen {
                        self.capturer?.stop()
                        self.startCapture()
                    }
                    reply(method)
                    return
                }
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
            reply("not_frontmost")
        }
    }

    /// Release the pinned app. Unless `goBack` is false, also return to the app that was in front
    /// before a Live turn opened another one. Either way that app is forgotten.
    private func restoreLiveFocus(goBack: Bool = true) {
        launching?.cancel()
        expectedApp = nil
        defer { returnApp = nil; liveBrowser = nil }
        guard goBack, let previous = returnApp, !previous.isTerminated, let browser = liveBrowser,
              Apps.frontmost == browser else { return }
        if activate(previous) {
            events.log("Live restored \(previous.localizedName ?? "?")")
        }
    }

    // MARK: - Incoming

    func handle(_ env: Envelope) {
        switch env.type {
        case EventType.sessionCreated:
            if let c = try? env.payload(SessionCreated.self) {
                sessionID = c.session
                events.connected(c)
            }
        case EventType.labelUpdated:
            if let l = try? env.payload(LabelUpdated.self) {
                if l.label == "Paused" || l.label == "Listening" { halt(nack: nil) }
                overlay?.model.setLabel(l.label, detail: l.detail)
                events.label(l)
            }
        case EventType.commands:
            if let c = try? env.payload(CommandsEvent.self) {
                queue += c.cmds.map { var w = $0; if w.frame_seq == nil { w.frame_seq = c.frame_seq }; return w }
                pump()
            }
        case EventType.safetyStarted, EventType.safetyFinished:
            if let s = try? env.payload(SafetyEvent.self) {
                events.safety(s, env.type == EventType.safetyFinished)
                if s.outcome == "block" { overlay?.model.showError(s.reason.map { String($0.prefix(40)) } ?? "Blocked for safety") }
            }
        case EventType.confirmRequest:
            if let r = try? env.payload(ConfirmRequest.self) { confirm(r) }
        case EventType.inkDraw:
            if let i = try? env.payload(InkDraw.self) { ink(i) }
        case EventType.say:
            if let s = try? env.payload(SayEvent.self) {
                overlay?.model.say(s.text)
                events.say(s.text)
            }
        case EventType.taskUpdated:
            if let t = try? env.payload(TaskUpdated.self) {
                if t.state == "done", overlay?.model.state != .error { overlay?.model.set(state: .done) }
                events.task(t)
            }
        case EventType.axQuery:
            if let q = try? env.payload(AXQuery.self) { answerAX(q) }
        case "live.refreshCapture":
            guard let data = try? env.payload([String: String].self), let key = data["query_id"] else { return }
            guard config.captureEnabled, connection.isOpen, !stopped,
                  live?.provider?.hasPrefix("local:") == true,
                  expectedApp == nil || (expectedApp?.isTerminated == false && Apps.frontmost == expectedApp) else {
                send("live.focusResult", ["query_id": key, "status": "capture target unavailable"])
                return
            }
            capturer?.stop()
            startCapture(retries: 0)
            send("live.focusResult", ["query_id": key, "status": "restarting"])
        case "live.bindFrame":
            guard let data = try? env.payload([String: String].self), let key = data["query_id"] else { return }
            guard !stopped, live != nil, config.mode == .drive,
                  let seq = UInt32(data["seq"] ?? ""), let owner = frameOwners[seq],
                  !owner.isTerminated, owner == Apps.frontmost else {
                send("live.focusResult", ["query_id": key, "status": "foreground_changed"])
                return
            }
            expectedApp = owner
            send("live.focusResult", ["query_id": key, "status": "ready"])
        case "live.verifyWindow":
            if let data = try? env.payload([String: String].self), let key = data["query_id"] {
                verifyLiveWindow(key, submit: data["submit"] == "yes")
            }
        case "live.prepareInput":
            if let data = try? env.payload([String: String].self), let key = data["query_id"],
               let text = data["text"], !stopped, live != nil {
                let identity = expectedApp?.bundleIdentifier ?? data["app"] ?? ""
                work.async { [weak self] in
                    guard let self else { return }
                    let result = self.inputFocus.prepare(appName: identity, text: text,
                                                         navigation: data["navigation"] == "yes")
                    DispatchQueue.main.async {
                        self.send("live.focusResult", ["query_id": key, "status": result])
                    }
                }
            }
        case EventType.liveDispatch:
            if let d = try? env.payload(LiveDispatch.self) { fence.update(d) }
        case LiveSettingsRequest.event:
            break  // the app reads the report itself (AppState)
        case "live.watchSound":
            if let data = try? env.payload([String: String].self) { watchSound(data["token"]) }
        case EventType.livePlayback:
            if let p = try? env.payload(LivePlayback.self) { hearApp(p) }
        case "live.openApp":
            if let request = try? env.payload([String: String].self),
               let name = request["name"], let query = request["query_id"] {
                openLiveApp(name, query: query, restore: request["restore"] == "yes")
            }
        case "live.restoreFocus":
            restoreLiveFocus(goBack: (try? env.payload([String: String].self))?["restore"] != "no")
        case EventType.liveState:
            if let l = try? env.payload(LiveState.self) {
                live = l.on ? l : nil
                if !l.on { fence.update(nil); stopHearing(); restoreLiveFocus(); voice.flush() }
                overlay?.model.set(state: l.on ? .listening : .idle)
                if let e = l.error { overlay?.model.showError(e) }
                events.liveState(l)
            }
        case EventType.liveTranscript:
            if let t = try? env.payload(LiveTranscript.self) {
                if t.role == "user" { overlay?.model.transcript(t.text) } else { overlay?.model.say(t.text) }
                events.liveTranscript(t)
            }
        case EventType.liveActivity:
            if let a = try? env.payload(LiveActivity.self) {
                if a.interrupted == true { voice.flush() }
                if a.who == "user", a.active, !busy { overlay?.model.set(state: .listening) }
                events.liveActivity(a)
            }
        case EventType.clockReport:
            if let c = try? env.payload(ClockReport.self) { events.clock(c) }
        case EventType.error:
            if let e = try? env.payload(ErrorEvent.self) {
                overlay?.model.showError(e.message)
                events.error(e)
            }
        default:
            events.log("unhandled event \(env.type)")
        }
    }

    func confirm(_ r: ConfirmRequest) {
        if let o = overlay {
            o.model.requestConfirm(id: r.confirm_id, summary: r.summary, countdown: min(r.countdown_s, 10))
        } else {
            let ok = config.autoConfirm ?? false
            events.log("confirmation \(ok ? "approved" : "denied") by --confirm policy")
            send(EventType.confirmReply, ConfirmReply(confirmID: r.confirm_id, approved: ok))
        }
    }

    func ink(_ i: InkDraw) {
        guard let o = overlay else { return }
        if i.shape == "clear" { o.model.ink.removeAll(); return }
        guard let m = latest else { return }
        let x = i.params["x"]?.double ?? 0, y = i.params["y"]?.double ?? 0
        let w = i.params["w"]?.double ?? i.params["r"].map { ($0.double ?? 10) * 2 } ?? 40
        let h = i.params["h"]?.double ?? w
        let a = m.toGlobal(x, y), b = m.toGlobal(x + w, y + h)
        let color = Theme.Palette.canopy
        o.model.draw(.init(shape: i.shape, rect: CGRect(x: a.x, y: a.y, width: b.x - a.x, height: b.y - a.y), color: color,
                           until: BuddyModel.now + Double(i.ttl_ms ?? 1200) / 1000, text: i.params["text"]?.string))
    }

    // MARK: - Commands

    /// Run queued commands one at a time; acknowledge each.
    func pump() {
        guard inFlight == nil, !queue.isEmpty else { return }
        let cmd = queue.removeFirst()
        inFlight = cmd
        busy = true
        guard let backend = backend(for: cmd) else {
            finish(cmd, ExecOutcome(ok: false, error: "mode_unavailable", via: "none"))
            return
        }
        let ticket = fence.ticket
        let mapping = cmd.frame_seq.flatMap { frames[$0] } ?? latest
        let parsed = CommandParser.parse(cmd.line, width: mapping?.shotW, height: mapping?.shotH)
        guard let p = parsed, let command = p.command else {
            var reason = "unparsed"
            if case .rejected(let r)? = parsed?.result { reason = r }
            finish(cmd, ExecOutcome(ok: false, error: "bad_command: \(reason)", via: "none"))
            return
        }
        if command.element != nil {
            runElement(cmd, command, backend: backend, ticket: ticket)
            return
        }
        if let pt = command.point, history.isStale(seq: cmd.frame_seq, now: clock.now(), point: pt) {
            finish(cmd, ExecOutcome(ok: false, error: "stale_target", via: "none"))
            return
        }
        // Never block the serial input queue (and therefore Stop) on a wait.
        if case .wait(let ms) = command {
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(ms)) { [weak self] in
                guard let self, self.fence.ticket == ticket else { return }
                self.finish(cmd, ExecOutcome(ok: true, via: "noop", postedAt: self.clock.now()))
            }
            return
        }
        // The Drop flies to the target first; the action fires on landing.
        var target: CGPoint?
        if let pt = command.point, let m = mapping {
            let g = m.toGlobal(Double(pt.x), Double(pt.y))
            target = CGPoint(x: g.x, y: g.y)
        }
        let pinned = expectedApp  // now: the brain may release the pin while the Drop flies
        let run = { [weak self] in
            guard let self, self.fence.ticket == ticket else { return }
            let guardInput = self.live != nil && backend.mode != .dryRun
            self.started = cmd.cmd_id
            self.work.async {
                let out: ExecOutcome
                if let why = self.fence.refusal(ticket: ticket, generation: cmd.live_generation) {
                    out = ExecOutcome(ok: false, error: why, via: "none")
                } else if guardInput && ((pinned != nil && Apps.frontmost != pinned) ||
                    !self.inputFocus.permits(command, executor: backend)) {
                    out = ExecOutcome(ok: false, error: "focus_changed", via: "none")
                } else if let why = self.fence.refusal(ticket: ticket, generation: cmd.live_generation) {
                    out = ExecOutcome(ok: false, error: why, via: "none")  // reading the focused field took time
                } else {
                    out = backend.execute(command, mapping: mapping)
                }
                DispatchQueue.main.async { self.settle(cmd, out, ticket: ticket) }
            }
        }
        if let o = overlay, let t = target, config.flyBeforeActing {
            o.model.fly(to: t) { run() }
        } else {
            run()
        }
    }

    /// What the brain gets for one command: `error` and `observed` only,
    /// never `localNote`.
    /// `press #N` and friends: resolve N in the table the brain named, then
    /// re-read and act on the executor's queue (never on the main thread).
    func runElement(_ cmd: WireCommand, _ command: Command, backend: Executor, ticket: UUID) {
        guard let ref = cmd.element, ref.n == command.element, let entry = tables.lookup(table: ref.table, n: ref.n) else {
            // An unknown or dropped table: the brain replans on a newer one.
            finish(cmd, ExecOutcome(ok: false, error: "stale_target", via: "none"))
            return
        }
        let mapping = latest
        let run = { [weak self] in
            guard let self, self.fence.ticket == ticket else { return }
            self.started = cmd.cmd_id
            self.work.async {
                let out: ExecOutcome
                if let why = self.fence.refusal(ticket: ticket, generation: cmd.live_generation) {
                    out = ExecOutcome(ok: false, error: why, via: "none")
                } else {
                    out = backend.executeElement(command, node: entry.ref, expected: entry.snapshot, mapping: mapping)
                }
                DispatchQueue.main.async { self.settle(cmd, out, ticket: ticket) }
            }
        }
        if let o = overlay, let c = entry.snapshot.center, config.flyBeforeActing {
            o.model.fly(to: CGPoint(x: c.x, y: c.y)) { run() }
        } else {
            run()
        }
    }

    func commandResult(_ cmd: WireCommand, _ out: ExecOutcome) -> CommandResult {
        var obs = out.observedJSON
        if case .object(var o) = obs, !out.planned.isEmpty, config.mode == .dryRun {
            o["planned"] = .array(out.planned.prefix(12).map { .string($0.describe) })
            obs = .object(o)
        }
        return CommandResult(cmdID: cmd.cmd_id, ok: out.ok, at: out.postedAt ?? clock.now(), error: out.error, observed: obs)
    }

    /// A command came back from the input queue. If it was interrupted meanwhile, a Live brain
    /// still learns whether it ran, so that it neither repeats nor forgets it.
    func settle(_ cmd: WireCommand, _ out: ExecOutcome, ticket: UUID) {
        if fence.ticket == ticket {
            finish(cmd, out)
        } else if cmd.live_generation != nil {
            send(EventType.commandResults, CommandResults(results: [commandResult(cmd, out)]))
        }
    }

    func finish(_ cmd: WireCommand, _ out: ExecOutcome) {
        guard inFlight?.cmd_id == cmd.cmd_id else { return }  // NACKed meanwhile
        started = nil
        inFlight = nil
        busy = !queue.isEmpty
        send(EventType.commandResults, CommandResults(results: [commandResult(cmd, out)]))
        // The local note may name another app: log and show it, never send it.
        // While the model may see Freefall the pill can land in a frame, so
        // it then shows the error without the name.
        if let note = out.localNote {
            events.log("cmd \(cmd.cmd_id): \(note)")
            if let o = overlay { o.model.showError(o.visibleToCapture ? "Blocked by another app" : note) }
        }
        events.commandDone(cmd, out)
        if !queue.isEmpty {
            DispatchQueue.main.async { [weak self] in self?.pump() }
        }
    }

    // MARK: - Stop paths

    func userInput(_ d: InputArbiter.Decision) {
        switch d {
        case .ignore: return
        case .interrupt: halt(nack: .userInput)
        case .killAll:
            halt(nack: .escape)
            stopped = true
            stopHearing()
            restoreLiveFocus()
            overlay?.model.set(state: .paused, text: "Stopped")
        }
    }

    public func userStop() {
        stopped = true
        stopHearing()
        restoreLiveFocus()
        halt(nack: .escape)
    }

    /// Cancel pending work, release held input, tell the brain.
    func halt(nack scope: NackScope?) {
        let cut = ([inFlight] + queue.map { Optional($0) }).compactMap { $0 }
        let ids = cut.map(\.cmd_id)
        // These never reached the input queue. The one that did reports for itself (settle).
        let unsent = cut.filter { $0.live_generation != nil && $0.cmd_id != started }
        started = nil
        queue.removeAll()
        if scope == .escape { voice.flush() }
        inFlight = nil
        busy = false
        fence.invalidate()  // before the wait below, so a queued action is refused and not waited for
        let released = work.sync {
            simulation.releaseAll()
            return executor.releaseAll()
        }
        defer {
            if !unsent.isEmpty {
                let dead = ExecOutcome(ok: false, error: "superseded", via: "none")
                send(EventType.commandResults, CommandResults(results: unsent.map { commandResult($0, dead) }))
            }
        }
        guard let scope else { return }
        if !ids.isEmpty || scope == .escape || !released.isEmpty {
            send(EventType.inputNack, InputNack(scope: scope, cmdIDs: ids, released: released))
            events.log("nack \(scope.rawValue) cmds=\(ids) released=\(released)")
        }
    }

    /// Release held keys and buttons if the process dies with them down.
    func installCrashRelease() {
        ClientSession.current = self
        atexit { ClientSession.current?.executor.releaseAll() }
        for sig in [SIGINT, SIGTERM, SIGHUP] {
            signal(sig) { s in
                ClientSession.current?.executor.releaseAll()
                signal(s, SIG_DFL)
                raise(s)
            }
        }
    }

    nonisolated(unsafe) static weak var current: ClientSession?
}
