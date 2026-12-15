import Foundation

/// A saved Chat Completions endpoint. Credentials are keyed by UUID, never encoded.
public struct ProviderProfile: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public let name: String
    public let address: String
    public let model: String
    public var account: String { "Freefall.profile." + id.uuidString }

    public init?(name: String, address: String, model: String) {
        let title = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty, title.count <= 48, title.lowercased() != "local",
              !BrainLaunch.builtins.contains(where: { $0.name.lowercased() == title.lowercased() }),
              let normalized = BrainLaunch.normalizedBaseURL(address),
              let u = URL(string: normalized),
              u.scheme == "https" || BrainLaunch.localEndpoint(normalized) != nil else { return nil }
        self.id = UUID()
        self.name = title
        self.address = normalized
        self.model = model
    }

    public static var saved: [Self] {
        get {
            guard let data = UserDefaults.standard.data(forKey: "providerProfiles") else { return [] }
            return (try? JSONDecoder().decode([Self].self, from: data)) ?? []
        }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: "providerProfiles") }
    }

    var provider: BrainLaunch.Provider {
        .init(name: name, vendor: "profile", keyAccount: account, defaultModel: model,
              keyHint: "OpenAI-compatible vision and tools", baseURL: address)
    }
}

// MARK: - Experimental local Live paths

/// The four experiments. Raw values are the brain's setting names
/// (src/freefall/live/contracts.py). All are off unless the user turns one on.
public enum LiveFeature: String, Codable, CaseIterable, Sendable {
    case fastCommands = "live_fast_commands"
    case timeline = "live_timeline"
    case playback = "live_playback"
    case observer = "live_observer"

    public var needsTimeline: Bool { self == .playback || self == .observer }

    public var title: String {
        switch self {
        case .fastCommands: return "Fast commands"
        case .timeline: return "Screen history"
        case .playback: return "Sound from the target app"
        case .observer: return "Local observer"
        }
    }

    public var detail: String {
        switch self {
        case .fastCommands: return "Handles simple requests such as scrolling without the planner."
        case .timeline: return "Keeps the last moments of the screen in memory, so you can refer to them."
        case .playback: return "Hears one app you choose, for sound cues. It is never used as speech."
        case .observer: return "A model on this Mac describes what it sees and hears. It cannot act."
        }
    }
}

/// What decides whether a chosen experiment may run right now.
public struct LiveContext: Equatable, Sendable {
    public var localBrain: Bool  // the brain URL points at this Mac
    public var localLive: Bool  // Live runs through the selected planner, not a cloud realtime service
    public var target: String?  // the one app this session is limited to
    public init(localBrain: Bool, localLive: Bool, target: String?) {
        self.localBrain = localBrain
        self.localLive = localLive
        self.target = target
    }
}

public enum LiveBlock: Equatable, Sendable {
    case cloudLive, remoteBrain, noTimeline, noApp, otherApp

    public var text: String {
        switch self {
        case .cloudLive: return "Works only when Live uses the selected planner on a model server. See Models."
        case .remoteBrain: return "Needs a brain on this Mac."
        case .noTimeline: return "Turn on Screen history first."
        case .noApp: return "Choose a target app in Background mode first."
        case .otherApp: return "Allowed for another app only. Turn it off and on to allow the current target."
        }
    }
}

/// One provider's saved experiment choices.
public struct LiveSettings: Equatable, Sendable {
    public private(set) var on: Set<LiveFeature> = []
    /// Bundle id of the only app whose sound the user allowed.
    public private(set) var playbackApp: String?

    public init() {}

    /// Screen history going off takes its dependents with it, so turning it on
    /// again later never brings back app sound by itself.
    public mutating func set(_ feature: LiveFeature, _ value: Bool, target: String? = nil) {
        if value {
            guard !feature.needsTimeline || on.contains(.timeline) else { return }
            if feature == .playback {
                guard let target, !target.isEmpty else { return }
                playbackApp = target
            }
            on.insert(feature)
        } else {
            on.remove(feature)
            if feature == .timeline { on = on.filter { !$0.needsTimeline } }
            if !on.contains(.playback) { playbackApp = nil }
        }
    }

    public func block(_ feature: LiveFeature, in c: LiveContext) -> LiveBlock? {
        if !c.localLive { return .cloudLive }
        if feature.needsTimeline {
            if !c.localBrain { return .remoteBrain }
            if !on.contains(.timeline) { return .noTimeline }
        }
        if feature == .playback {
            guard let target = c.target else { return .noApp }
            if on.contains(.playback), playbackApp != target { return .otherApp }
        }
        return nil
    }

    public func allowed(in c: LiveContext) -> Set<LiveFeature> { on.filter { block($0, in: c) == nil } }

    // Stored per provider, like `modelFor.`. Unknown versions and names load as off.
    static let version = 1
    public static func key(_ provider: String) -> String { "liveFeaturesFor." + provider }

    public static func load(provider: String, from defaults: UserDefaults) -> LiveSettings {
        var s = LiveSettings()
        guard let saved = defaults.dictionary(forKey: key(provider)), saved["v"] as? Int == version,
              let names = saved["on"] as? [String] else { return s }
        let wanted = Set(names.compactMap(LiveFeature.init))
        for f in LiveFeature.allCases where wanted.contains(f) {  // timeline comes before its dependents
            s.set(f, true, target: saved["playbackApp"] as? String)
        }
        return s
    }

    public func save(provider: String, to defaults: UserDefaults) {
        guard !on.isEmpty else { return defaults.removeObject(forKey: Self.key(provider)) }
        var saved: [String: Any] = ["v": Self.version, "on": on.map(\.rawValue).sorted()]
        saved["playbackApp"] = playbackApp
        defaults.set(saved, forKey: Self.key(provider))
    }
}

/// `live.settings`, app to brain. Sent only to a brain that announced support.
public struct LiveSettingsRequest: Codable, Equatable, Sendable {
    public static let event = "live.settings"  // the report uses the same name
    public var rev: Int
    public var settings: [String: Bool]
    public var playback_app: String?

    init(rev: Int, on: Set<LiveFeature>, playbackApp: String?) {
        self.rev = rev
        settings = Dictionary(uniqueKeysWithValues: LiveFeature.allCases.map { ($0.rawValue, on.contains($0)) })
        playback_app = on.contains(.playback) ? playbackApp : nil
    }

    func wants(_ f: LiveFeature) -> Bool { settings[f.rawValue] == true }
}

/// `live.settings`, brain to app: what really runs. An unknown state or a
/// missing feature fails to decode, so it never counts as a confirmation.
public struct LiveSettingsReport: Decodable, Equatable, Sendable {
    public enum State: String, Decodable, Sendable {
        case off  // not running and its buffers are gone
        case ready  // accepted, starts with Live
        case starting, on, degraded
        case unavailable  // cannot run; holds nothing either
        var running: Bool { self == .starting || self == .on || self == .degraded }
        /// No work and no buffers, so a switch that should be off is off.
        var ended: Bool { self == .off || self == .unavailable }
    }
    struct Feature: Decodable, Equatable, Sendable {
        var state: State
        var reason: String?
    }
    public let rev: Int
    let features: [LiveFeature: Feature]
    public let playbackApp: String?

    enum CodingKeys: String, CodingKey { case rev, features, playback_app }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rev = try c.decode(Int.self, forKey: .rev)
        playbackApp = try c.decodeIfPresent(String.self, forKey: .playback_app)
        let raw = try c.decode([String: Feature].self, forKey: .features)
        var out: [LiveFeature: Feature] = [:]
        for f in LiveFeature.allCases {
            guard let v = raw[f.rawValue] else {
                throw DecodingError.dataCorruptedError(forKey: .features, in: c, debugDescription: "missing feature")
            }
            out[f] = v
        }
        features = out
    }

    public func state(_ f: LiveFeature) -> State { features[f]!.state }
    func reason(_ f: LiveFeature) -> String { features[f]!.reason ?? "" }
}

/// What to show beside one switch.
public struct LiveFeatureStatus: Equatable, Sendable {
    public enum Level: Sendable { case off, waiting, running, problem }
    public var level: Level
    public var text: String
}

/// One connection's side of the settings exchange. Make a new one per session.
public struct LiveSettingsLink: Equatable, Sendable {
    public private(set) var report: LiveSettingsReport?
    public private(set) var sent: LiveSettingsRequest?
    private var maybeOn: Set<LiveFeature> = []  // asked for or seen, and not reported ended since

    public init() {}

    var acknowledged: Bool { sent != nil && report?.rev == sent?.rev }

    /// Switches that should be off and that the brain has not confirmed as off.
    public var unconfirmedOff: Set<LiveFeature> { maybeOn.filter { sent?.wants($0) != true } }

    /// The next request, or nil when the brain is too old or already has it.
    public mutating func request(_ s: LiveSettings, in c: LiveContext) -> LiveSettingsRequest? {
        guard report != nil else { return nil }
        let on = s.allowed(in: c)
        let next = LiveSettingsRequest(rev: (sent?.rev ?? 0) + 1, on: on, playbackApp: s.playbackApp)
        if let sent, sent.settings == next.settings, sent.playback_app == next.playback_app { return nil }
        sent = next
        maybeOn.formUnion(on)
        return next
    }

    public mutating func receive(_ r: LiveSettingsReport) {
        guard r.rev >= report?.rev ?? 0, r.rev <= sent?.rev ?? 0 else { return }
        report = r
        let seen = Set(LiveFeature.allCases.filter { !r.state($0).ended })
        maybeOn = acknowledged ? seen : maybeOn.union(seen)
    }

    /// Open inputs in plain words. App sound is listed only when the brain reports it.
    public func inputs(microphone: Bool, screen: Bool, appName: (String) -> String) -> [String] {
        var out: [String] = []
        if microphone { out.append("Microphone") }
        if screen { out.append("Screen") }
        if let report, report.state(.playback).running {
            out.append("Sound from " + (report.playbackApp.map(appName) ?? "an app"))
        }
        return out
    }

    public func status(_ f: LiveFeature, _ s: LiveSettings, in c: LiveContext, connected: Bool) -> LiveFeatureStatus {
        if connected, unconfirmedOff.contains(f) { return .init(level: .problem, text: "Turning off. The brain has not confirmed it yet.") }
        let block = s.block(f, in: c)
        guard s.on.contains(f) else { return .init(level: .off, text: block?.text ?? "") }
        if let block { return .init(level: .problem, text: "Not running. " + block.text) }
        guard connected else { return .init(level: .waiting, text: "Not connected to the brain.") }
        guard let report else { return .init(level: .problem, text: "Not running. This brain does not support it, so Live works as before.") }
        guard acknowledged else { return .init(level: .waiting, text: "Waiting for the brain to confirm.") }
        switch report.state(f) {
        case .ready: return .init(level: .waiting, text: "Ready. Starts with Live.")
        case .starting: return .init(level: .waiting, text: "Starting.")
        case .on: return .init(level: .running, text: "Running.")
        case .degraded: return .init(level: .problem, text: "Running with problems. " + Self.why(f, report.reason(f)))
        case .off: return .init(level: .problem, text: "Not running. The brain kept it off.")
        case .unavailable: return .init(level: .problem, text: "Not running. " + Self.why(f, report.reason(f)))
        }
    }

    /// Plain words for a contracts.Reason code. Text from the brain is never shown.
    static func why(_ f: LiveFeature, _ reason: String) -> String {
        switch reason {
        case "unavailable": return f == .observer ? "The local model is not available. Live continues without it." : "It is not available. Live continues without it."
        case "unsupported": return "This brain does not support it."
        case "privacy": return "Privacy rules do not allow it here."
        case "missing": return f == .playback ? "There is no target app to hear." : "Something it needs is missing."
        case "target_changed": return "The target app changed."
        case "timeout": return "It is too slow right now."
        case "gap": return "Some data was lost."
        default: return "Something went wrong. Live continues without it."
        }
    }
}
