import AppKit
import AVFoundation
import Combine
import FreefallClient
import FreefallCore
import Security

/// One executed line and its six clocks (ms), for the popover and History.
struct Step: Identifiable, Codable, Equatable {
    enum Status: String, Codable { case done, active, waiting, todo, failed }
    var id: String  // cmd_id
    var line: String
    var text: String  // plain words: "Typed \"Jev\""
    var status: Status
    var ok = true
    var via = ""
    var see: Double?, send: Double?, think: Double?, act: Double?, app: Double?, check: Double?
    var waitedMs: Double?  // confirmation wait inside Act
    var totalMs: Double { [see, send, think, act, app, check].compactMap { $0 }.reduce(0, +) }
}

struct TaskRecord: Identifiable, Codable, Equatable {
    var id: String
    var title: String
    var state: String  // active | queued | done | stopped
    var started: Date
    var ended: Date?
    var mode: String
    var notes: [String] = []
    var steps: [Step] = []
    var duration: Double { (ended ?? Date()).timeIntervalSince(started) }
    var landed: Bool { state == "done" }
}

enum ConnectionStatus: Equatable { case off, connecting, connected, unreachable(String) }

/// App-wide state. Settings persist in UserDefaults, history in Application
/// Support, API keys in the Keychain (never in files).
final class AppState: ObservableObject {
    static let shared = AppState()

    @Published var backgroundTarget: String? {
        didSet {
            guard oldValue != backgroundTarget else { return }
            stop()
            if session != nil { connect() }
        }
    }
    @Published var mode: InputMode {
        didSet {
            defaults.set(mode.rawValue, forKey: "mode")
            if mode != oldValue, let active = session {
                active.close()
                session = nil
                status = .off
                if live { connect() }
            }
        }
    }
    @Published var brainURL: String { didSet { defaults.set(brainURL, forKey: "brainURL") } }
    @Published var provider: String { didSet { defaults.set(provider, forKey: "provider") } }
    @Published var model: String { didSet { defaults.set(model, forKey: "model") } }
    @Published var driveConsent: Bool { didSet { defaults.set(driveConsent, forKey: "driveConsent"); if !driveConsent && mode == .drive { mode = .background } } }
    @Published var confirmRisky: Bool { didSet { defaults.set(confirmRisky, forKey: "confirmRisky") } }
    @Published var countdown: Int { didSet { defaults.set(countdown, forKey: "countdown") } }
    @Published var showBuddy: Bool { didSet { defaults.set(showBuddy, forKey: "showBuddy"); overlay.model.visible = showBuddy } }
    @Published var followCursor: Bool { didSet { defaults.set(followCursor, forKey: "followCursor"); overlay.model.followPointer = followCursor } }
    @Published var speed: Double { didSet { defaults.set(speed, forKey: "speed") } }
    @Published var letModelSeeFreefall: Bool { didSet { defaults.set(letModelSeeFreefall, forKey: "seeFreefall") } }
    @Published var onboarded: Bool { didSet { defaults.set(onboarded, forKey: "onboarded") } }

    @Published var autoStartBrain: Bool { didSet { defaults.set(autoStartBrain, forKey: "autoStartBrain") } }

    @Published var status: ConnectionStatus = .off
    @Published var label: BuddyState = .idle
    @Published var tasks: [TaskRecord] = []
    @Published var draft = ""
    @Published var listening = false { didSet { overlay.model.micOpen = listening || live } }
    @Published var live = false { didSet { overlay.model.micOpen = listening || live } }
    @Published var liveDetail: String?
    /// Live backend: a saved choice, else local Live when the model runs on your own server.
    var liveProvider: String {
        LiveProviders.forApp(defaults.string(forKey: "liveProvider"), localModel: BrainLaunch.provider(named: provider).isServer)
    }
    /// Experimental local Live paths chosen for the current provider.
    @Published private(set) var liveSettings = LiveSettings()
    /// What the brain of this session was told and what it confirmed.
    @Published private(set) var liveLink = LiveSettingsLink()
    private var offRetried = false
    /// One line about the brain: who runs it, or what went wrong, in plain words.
    @Published var brainNote: String?
    /// The first-run dry run: nil = not run, else what happened.
    @Published var demo: DemoState = .idle

    enum DemoState: Equatable { case idle, running, done(planned: Int, said: String), failed(String) }

    let defaults = UserDefaults.standard
    let overlay = OverlayController()
    let brain = BrainProcess()
    var pendingText: [String] = []
    var forcedMode: InputMode?
    var session: ClientSession?
    private var recovery = LiveRecovery()
    let mic = MicStreamer()
    var audioSeq: UInt32 = 0
    var confirmStarted: [String: Date] = [:]

    init() {
        let d = UserDefaults.standard
        backgroundTarget = d.string(forKey: "backgroundTarget")
        mode = InputMode(rawValue: d.string(forKey: "mode") ?? "") ?? .background
        brainURL = d.string(forKey: "brainURL") ?? Freefall.defaultBrainURL
        let saved = d.string(forKey: "provider") ?? "OpenAI"
        provider = saved == "Local" ? "Ollama" : saved
        model = d.string(forKey: "model") ?? "gpt-6-luna"
        driveConsent = d.bool(forKey: "driveConsent")
        confirmRisky = d.object(forKey: "confirmRisky") as? Bool ?? true
        countdown = d.object(forKey: "countdown") as? Int ?? 3
        showBuddy = d.object(forKey: "showBuddy") as? Bool ?? true
        followCursor = d.object(forKey: "followCursor") as? Bool ?? false
        speed = d.object(forKey: "speed") as? Double ?? 0.5
        letModelSeeFreefall = d.bool(forKey: "seeFreefall")
        onboarded = d.bool(forKey: "onboarded")
        autoStartBrain = d.object(forKey: "autoStartBrain") as? Bool ?? true
        tasks = HistoryStore.load()
        liveSettings = .load(provider: provider, from: d)
    }

    var providerSpec: String { BrainLaunch.spec(provider: provider, model: model) }

    /// What the session gets: Demo forces dry run whatever the mode switch says.
    var effectiveMode: InputMode {
        BrainLaunch.effectiveMode(requested: forcedMode ?? mode, provider: provider, driveConsent: driveConsent)
    }

    /// Keychain accounts handed to the brain we start, as environment variables
    /// of that process only: the selected provider's, the Live model's, and
    /// OpenAI's (speech-to-text, safety checker). Read only for our own brain.
    var keyAccountsForBrain: [String] {
        BrainLaunch.brainKeyAccounts(provider: provider, liveProvider: liveProvider)
    }

    /// What to say when the app uses a brain it did not start.
    var externalBrainNote: String {
        let account = BrainLaunch.provider(named: provider).keyAccount
        return BrainLaunch.externalBrainNote(brainURL: brainURL, provider: provider,
                                             keySaved: account.map { KeychainStore.has(account: $0) } ?? false)
    }

    // MARK: - Your own model servers

    @Published var serverModels: [String] = []
    @Published var serverNote: String?

    func serverURL(_ p: BrainLaunch.Provider) -> String {
        if ["deepseek", "profile"].contains(p.vendor) { return p.baseURL ?? "" }
        return defaults.string(forKey: "server.\(p.vendor)") ?? p.baseURL ?? ""
    }

    func setLiveTransport(_ spec: String) {
        if live { setLive(false) }
        defaults.set(spec, forKey: "liveProvider")
        objectWillChange.send()
        brainSettingsChanged()
    }

    private var discovery: URLSessionDataTask?
    private var discoveryID = UUID()

    /// False when the text is not an address; the old one stays.
    func setServerURL(_ raw: String, for p: BrainLaunch.Provider) -> Bool {
        guard !["deepseek", "profile"].contains(p.vendor), let u = BrainLaunch.normalizedBaseURL(raw) else { return false }
        defaults.set(u, forKey: "server.\(p.vendor)")
        objectWillChange.send()
        return true
    }

    func pick(provider name: String) {
        if live { setLive(false) }
        if listening { stopListening(cancel: true) }
        defaults.set(model, forKey: "modelFor." + provider)
        defaults.set(liveProvider, forKey: "transportFor." + provider)
        provider = name
        let selected = BrainLaunch.provider(named: name)
        model = defaults.string(forKey: "modelFor." + name) ?? selected.defaultModel
        let transport = selected.isServer ? LiveProviders.local :
            (selected.vendor == "openai" ? "openai-realtime:gpt-realtime-2.1" : LiveProviders.appDefault)
        let saved = defaults.string(forKey: "transportFor." + name)
        defaults.set(saved ?? transport, forKey: "liveProvider")
        serverModels = []
        serverNote = nil
        liveSettings = .load(provider: name, from: defaults)
        applyLiveSettings()
    }

    /// Ask the server which models it has; picks the first when none is chosen.
    func refreshModels(restart: Bool = true) {
        let p = BrainLaunch.provider(named: provider)
        guard p.isServer, let url = URL(string: serverURL(p) + "/models") else { return }
        discovery?.cancel()
        discoveryID = UUID()
        let ticket = discoveryID
        serverNote = "Looking for models"
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 5)
        if let a = p.keyAccount, let k = KeychainStore.read(account: a) { req.setValue("Bearer \(k)", forHTTPHeaderField: "Authorization") }
        discovery = DiscoverySession.shared.dataTask(with: req) { [weak self] data, resp, _ in
            let code = (resp as? HTTPURLResponse)?.statusCode
            let ids = data.map(BrainLaunch.modelIDs) ?? []
            DispatchQueue.main.async {
                guard let self, self.provider == p.name, self.discoveryID == ticket else { return }
                self.serverModels = code == 200 ? ids : []
                switch code {
                case nil: self.serverNote = "\(p.name) is not answering at \(self.serverURL(p))"
                case 200: self.serverNote = ids.isEmpty ? "No model loaded in \(p.name)" : nil
                case 401, 403: self.serverNote = "\(p.name) needs a key"
                default: self.serverNote = "\(p.name) answered with an error (\(code!))"
                }
                if code == 200, self.model.isEmpty, let first = ids.first {
                    self.model = first
                    if restart { self.brainSettingsChanged() }
                }
            }
        }
        discovery?.resume()
    }

    /// Plain-words check before a real run: does the picked provider have a key?
    var missingKey: String? {
        let p = BrainLaunch.provider(named: provider)
        guard (!p.isServer || p.vendor == "deepseek"), let account = p.keyAccount, !KeychainStore.has(account: account) else { return nil }
        return "\(p.name) needs a key. Paste it in Settings > Models."
    }

    var current: TaskRecord? { tasks.first { $0.state == "active" } }
    var recent: [TaskRecord] { Array(tasks.filter { $0.state != "active" }.prefix(3)) }

    // MARK: - Session

    private func recoverLive() {
        guard live else { return }
        guard let retry = recovery.next() else {
            endLive(notify: false)
            overlay.model.showError("Live disconnected. Turn Live on to retry.")
            return
        }
        liveDetail = "Reconnecting"
        NSLog("Freefall: Live reconnect in %.1fs", retry.delay)
        DispatchQueue.main.asyncAfter(deadline: .now() + retry.delay) { [weak self] in
            guard let self, self.live, self.recovery.current(retry.revision) else { return }
            self.connect()
        }
    }

    func connect() {
        recovery.invalidate()
        if live { liveDetail = "Reconnecting" }
        session?.close()
        session = nil
        status = .connecting
        guard autoStartBrain, BrainLaunch.localEndpoint(brainURL) != nil else {
            brainNote = brain.running ? nil : externalBrainNote  // keys are never pushed to a brain we did not start
            openSession()
            return
        }
        brainNote = brain.running ? nil : "Starting the brain"
        let accounts = keyAccountsForBrain
        // Where the picked server is. Not a key, so it is passed separately.
        let picked = BrainLaunch.provider(named: provider)
        brain.extraEnvironment = picked.isServer ? [BrainLaunch.baseURLVariable(picked): serverURL(picked)] : [:]
        if picked.vendor == "profile" { brain.extraEnvironment["FREEFALL_PROFILE_API_KEY"] = "" }
        brain.ensure(brainURL: brainURL, providerSpec: providerSpec, keys: {
            var keys = KeychainStore.keys(for: accounts)
            if picked.vendor == "profile", let account = picked.keyAccount {
                keys["FREEFALL_PROFILE_API_KEY"] = keys.removeValue(forKey: account)
            }
            return keys
        }) { [weak self] outcome in
            guard let self else { return }
            switch outcome {
            case .started:
                self.brainNote = nil
                self.openSession()
            case .alreadyRunning:
                self.brainNote = self.brain.running ? nil : self.externalBrainNote
                self.openSession()
            case .failed(let why):
                self.brainNote = why
                self.status = .unreachable(why)
                self.failPending(why)
                self.recoverLive()
            }
        }
    }

    /// A key or the model changed: restart the brain we started so it picks them up.
    func brainSettingsChanged() {
        guard brain.running else {
            if session != nil || (autoStartBrain && onboarded) { connect() }  // re-apply the effective mode (Demo = dry run)
            return
        }
        DispatchQueue.global().async { [self] in
            brain.stop()
            DispatchQueue.main.async { self.connect() }
        }
    }

    func failPending(_ why: String) {
        pendingText.removeAll()
        if demo == .running {
            demo = .failed(why)
            forcedMode = nil  // the next session uses the mode the user picked
        }
    }

    func openSession() {
        session?.close()
        var cfg = SessionConfig()
        if let u = URL(string: brainURL) { cfg.brainURL = u }
        cfg.mode = effectiveMode
        if cfg.mode == .background { cfg.targetApp = backgroundTarget }
        cfg.driveConsent = driveConsent
        cfg.capture.includeOwnWindows = letModelSeeFreefall
        overlay.setVisibleToCapture(letModelSeeFreefall)
        cfg.speakLive = true
        let s = ClientSession(config: cfg, overlay: overlay)
        s.events.connected = { [weak self, weak s] _ in
            guard let self, let s, self.session === s else { return }
            self.status = .connected
            self.applyLiveSettings()  // before Live starts, so nothing runs that is off here
            let queued = self.pendingText
            self.pendingText.removeAll()
            queued.forEach { self.session?.sendText($0) }
            if self.live { s.startLive(provider: self.liveProvider) }  // a reconnect keeps Live on
        }
        s.events.disconnected = { [weak self, weak s] why in
            // A session we closed on purpose (reconnect, demo) reports late; ignore it.
            guard let self, let s, self.session === s else { return }
            self.status = .unreachable(why)
            self.failPending(why)
            self.session = nil
            if s.stopped { self.endLive(notify: false) }
            else { self.recoverLive() }
        }
        s.events.liveState = { [weak self, weak s] l in
            guard let self, let s, self.session === s else { return }
            if l.on { self.recovery.reset() }
            if !l.on && self.live { self.endLive(notify: false) }
            self.liveDetail = l.detail  // after endLive, which clears it and resets the buddy
            if let e = l.error { self.overlay.model.showError(e) }
        }
        s.events.say = { [weak self] text in self?.demoSaid = text }
        s.events.label = { [weak self] l in 
            guard let self else { return }
            let s = BuddyState(label: l.label)
            self.label = s == .listening && !self.listening && !self.live ? .idle : s
        }
        s.events.task = { [weak self] t in self?.taskUpdated(t) }
        s.events.commandDone = { [weak self] c, out in self?.commandDone(c, out) }
        s.events.clock = { [weak self] c in self?.clock(c) }
        s.events.log = { NSLog("Freefall: %@", $0) }
        status = .connecting
        session = s
        s.start()
        listenForLiveSettings(s)
    }

    // MARK: - Experimental local Live paths

    /// The brain's settings report goes to the link, everything else to the session.
    func listenForLiveSettings(_ s: ClientSession) {
        liveLink = LiveSettingsLink()
        let forward = s.connection.onEvent
        s.connection.onEvent = { [weak self, weak s] env in
            guard env.type == LiveSettingsRequest.event else { forward?(env); return }
            guard let self, let s, self.session === s,
                  let report = try? env.payload(LiveSettingsReport.self) else { return }
            self.liveLink.receive(report)
            if self.liveLink.unconfirmedOff.isEmpty { self.offRetried = false }
            self.applyLiveSettings()
        }
    }

    var liveContext: LiveContext {
        // An open session keeps the address and target it started with.
        LiveContext(localBrain: BrainLaunch.localEndpoint(session?.config.brainURL.absoluteString ?? brainURL) != nil,
                    localLive: liveProvider == LiveProviders.local || liveProvider.hasPrefix(LiveProviders.local + ":"),
                    target: session.map(\.config.targetApp) ?? (effectiveMode == .background ? backgroundTarget : nil))
    }

    func liveStatus(_ f: LiveFeature) -> LiveFeatureStatus {
        liveLink.status(f, liveSettings, in: liveContext, connected: status == .connected)
    }

    /// Open inputs now. App sound counts only when the brain reports it.
    var activeInputs: [String] {
        let connected = status == .connected && session != nil
        // A report says nothing about a connection that is gone.
        return (connected ? liveLink : LiveSettingsLink()).inputs(microphone: live || listening, screen: connected, appName: Self.appName)
    }

    static func appName(_ bundleID: String) -> String { Apps.find(bundleID)?.localizedName ?? bundleID }

    func setLiveFeature(_ f: LiveFeature, _ on: Bool) {
        liveSettings.set(f, on, target: liveContext.target)
        liveSettings.save(provider: provider, to: defaults)
        applyLiveSettings()
    }

    /// Rollback: every experiment off for this provider. Live itself goes on.
    func turnOffExperiments() {
        liveSettings = LiveSettings()
        liveSettings.save(provider: provider, to: defaults)
        applyLiveSettings()
    }

    /// Stop control: ends Live, push to talk and any running action. The app
    /// keeps showing the screen to the brain while it is connected, as before.
    func stopInputs() {
        stopListening(cancel: true)
        stop()
        setLive(false)
    }

    /// Tell the brain what may run. Does nothing for a brain that never sent a report.
    private func applyLiveSettings() {
        guard let s = session, status == .connected, let request = liveLink.request(liveSettings, in: liveContext),
              let data = try? JSONValue.from(request) else { return }
        s.playbackApp = request.playback_app
        s.connection.send(Envelope(type: LiveSettingsRequest.event, session: s.sessionID, ts: s.clock.now(), data: data))
        guard !liveLink.unconfirmedOff.isEmpty else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak self, weak s] in
            guard let self, let s, self.session === s, self.liveLink.sent == request,
                  !self.liveLink.unconfirmedOff.isEmpty else { return }
            self.forceOff()
        }
    }

    /// The brain did not confirm that a feature ended. Ending the session (and
    /// our own brain) ends its work and memory. If that fails too, stay off.
    private func forceOff() {
        setLive(false)
        guard offRetried else {
            offRetried = true
            brainSettingsChanged()
            return
        }
        offRetried = false
        session?.close()
        session = nil
        let why = "The brain did not confirm that an experiment stopped, so Freefall disconnected."
        brainNote = why
        status = .unreachable(why)
        DispatchQueue.global().async { [brain] in brain.stop() }  // only stops a brain this app started
    }

    func ask(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        if let session, status == .connected {
            session.sendText(t)  // also resumes input after a stop
        } else {
            // Sent once the session is up (the brain may take a few seconds to start).
            pendingText.append(t)
            if status != .connecting { connect() }
        }
        draft = ""
    }

    // MARK: - First-run dry run

    var demoSaid = ""
    var demoTaskID: String?

    /// A safe first run: a dry-run session (nothing is posted to any app) with
    /// the picked model, or the scripted Demo model when no key is set.
    func runDemo() {
        if let missing = missingKey {
            demo = .failed(missing + " Or go back and pick the Demo model.")
            return
        }
        demo = .running
        demoSaid = ""
        demoTaskID = nil
        forcedMode = .dryRun
        pendingText = ["Find the most obvious button on screen and say what it does. Dry run: do not change anything."]
        connect()
    }

    /// Called from task updates; finishes the demo and returns to the chosen mode.
    func demoProgress(_ t: TaskUpdated) {
        guard demo == .running else { return }
        if demoTaskID == nil { demoTaskID = t.task_id }
        guard t.task_id == demoTaskID, t.state == "done" || t.state == "stopped" else { return }
        let planned = tasks.first { $0.id == t.task_id }?.steps.count ?? 0
        demo = t.state == "done" ? .done(planned: planned, said: demoSaid)
            : .failed(t.notes?.last ?? "The dry run stopped before it finished.")
        forcedMode = nil
        connect()
    }

    func stop() {
        pendingText.removeAll()  // a request still waiting for the brain is dropped too
        if live && status != .connected { endLive(notify: false) }
        session?.userStop()
    }

    // MARK: - Live

    /// Live on: the mic streams continuously to the live model, which watches
    /// the screen and acts through the same safety gate and modes.
    func setLive(_ on: Bool) {
        if on == live { return }
        if !on { endLive(notify: true); return }
        if listening { stopListening(cancel: true) }
        mic.onLevel = { [weak self] lv in DispatchQueue.main.async { self?.overlay.model.setMicLevel(lv) } }
        mic.onChunk = { [weak self] c in
            DispatchQueue.main.async {
                guard let self, self.live, let session = self.session,
                      session.live?.on == true, !session.stopped else { return }
                self.audioSeq &+= 1
                session.sendAudio(c, seq: self.audioSeq)
            }
        }
        do { try mic.start() } catch {
            overlay.model.showError("Microphone unavailable")
            return
        }
        live = true
        liveDetail = "Starting"
        if let session, status == .connected { session.startLive(provider: liveProvider) } else if status != .connecting { connect() }
        overlay.model.set(state: .listening)
    }

    func endLive(notify: Bool) {
        guard live else { return }
        recovery.reset()
        live = false
        liveDetail = nil
        mic.stop()
        if notify { session?.stopLive() }
        overlay.model.setMicLevel(0)
        overlay.model.set(state: .idle)
    }

    /// Push to talk: hold ⌃Space. In Live mode the mic is already open.
    func startListening() {
        guard !listening, !live else { return }
        if session == nil || status != .connected { connect() }
        session?.resumeInput()
        mic.onLevel = { [weak self] lv in DispatchQueue.main.async { self?.overlay.model.setMicLevel(lv) } }
        mic.onChunk = { [weak self] c in
            guard let self else { return }
            self.audioSeq &+= 1
            self.session?.sendAudio(c, seq: self.audioSeq)
        }
        do {
            try mic.start()
            listening = true
            overlay.model.set(state: .listening)
        } catch {
            overlay.model.showError("Microphone unavailable")
        }
    }

    func stopListening(cancel: Bool = false) {
        guard listening, !live else { return }
        mic.stop()
        listening = false
        session?.endAudio(cancel: cancel)
        overlay.model.set(state: cancel ? .idle : .thinking)
    }

    // MARK: - Task bookkeeping

    func taskUpdated(_ t: TaskUpdated) {
        if let i = tasks.firstIndex(where: { $0.id == t.task_id }) {
            tasks[i].state = t.state
            tasks[i].title = t.title
            if let n = t.notes { tasks[i].notes = n }
            if t.state == "done" || t.state == "stopped" { tasks[i].ended = tasks[i].ended ?? Date() }
        } else {
            tasks.insert(TaskRecord(id: t.task_id, title: t.title, state: t.state, started: Date(), mode: effectiveMode.rawValue, notes: t.notes ?? []), at: 0)
        }
        HistoryStore.save(tasks)
        demoProgress(t)
    }

    func commandDone(_ c: WireCommand, _ out: ExecOutcome) {
        guard let i = tasks.firstIndex(where: { $0.state == "active" }) else { return }
        var s = Step(id: c.cmd_id, line: c.line, text: Step.words(for: c.line), status: out.ok ? .done : .failed, ok: out.ok, via: out.via)
        if let w = confirmStarted.removeValue(forKey: c.cmd_id) { s.waitedMs = Date().timeIntervalSince(w) * 1000 }
        if let j = tasks[i].steps.firstIndex(where: { $0.id == c.cmd_id }) { tasks[i].steps[j] = s } else { tasks[i].steps.append(s) }
    }

    func clock(_ c: ClockReport) {
        for i in tasks.indices {
            if let j = tasks[i].steps.firstIndex(where: { $0.id == c.cmd_id }) {
                tasks[i].steps[j].see = c.obs
                tasks[i].steps[j].send = c.net
                tasks[i].steps[j].think = c.inf
                tasks[i].steps[j].act = c.disp
                tasks[i].steps[j].app = c.app
                tasks[i].steps[j].check = c.fb
                HistoryStore.save(tasks)
                return
            }
        }
    }
}

extension Step {
    /// Plain words for a command line ("click 712 116" -> "Clicked").
    static func words(for line: String) -> String {
        guard let c = CommandParser.parse(line)?.command else { return line }
        switch c {
        case .type(let t): return "Typed \"\(t)\""
        case .click: return "Clicked"
        case .double: return "Double-clicked"
        case .press(let k): return "Pressed \(k.joined(separator: "+"))"
        case .scroll: return "Scrolled"
        case .drag: return "Dragged"
        case .move: return "Moved"
        case .wait(let ms): return "Waited \(ms) ms"
        case .say(let t): return "Said \"\(t)\""
        case .done(let t): return t.isEmpty ? "Done" : t
        case .inspect: return "Looked closer"
        case .pressElement: return "Pressed"
        case .typeElement(_, let t): return "Typed \"\(t)\""
        case .focusElement: return "Focused"
        default: return line
        }
    }
}

enum HistoryStore {
    static var url: URL {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Freefall")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("history.json")
    }
    static func load() -> [TaskRecord] {
        guard let d = try? Data(contentsOf: url) else { return [] }
        var tasks = (try? JSONDecoder().decode([TaskRecord].self, from: d)) ?? []
        // Nothing is running at launch: a task left open by a quit or crash is over.
        for i in tasks.indices where tasks[i].state == "active" || tasks[i].state == "queued" {
            tasks[i].state = "stopped"
            tasks[i].ended = tasks[i].ended ?? tasks[i].started
        }
        return tasks
    }
    static func save(_ t: [TaskRecord]) {
        if let d = try? JSONEncoder().encode(Array(t.prefix(200))) { try? d.write(to: url, options: .atomic) }
    }
}

/// Permission checks; none of these prompt.
final class PermissionsModel: ObservableObject {
    @Published var screen = CGPreflightScreenCaptureAccess()
    @Published var accessibility = AXIsProcessTrusted()
    @Published var microphone = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    var timer: Timer?

    func poll() {
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in self?.refresh() }
    }
    func refresh() {
        screen = CGPreflightScreenCaptureAccess()
        accessibility = AXIsProcessTrusted()
        microphone = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    }
    static func open(_ pane: String) {
        // Until an app asks, macOS does not list it under Accessibility at all.
        if pane == "Privacy_Accessibility" { _ = AXPermission.check(prompt: true) }
        if let u = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)") { NSWorkspace.shared.open(u) }
    }
}


/// Model discovery must not forward a saved bearer key through redirects.
private final class DiscoverySession: NSObject, URLSessionTaskDelegate {
    static let shared = URLSession(configuration: .ephemeral, delegate: DiscoverySession(), delegateQueue: nil)
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}
