import Foundation
import Testing
@testable import FreefallCore

@Suite struct LiveSettingsTests {
    static let app = "com.example.player"
    let local = LiveContext(localBrain: true, localLive: true, target: app)

    /// A private store, so the tests never touch the app's saved settings.
    func withDefaults(_ body: (UserDefaults) throws -> Void) rethrows {
        let name = "LiveSettingsTests." + UUID().uuidString
        let d = UserDefaults(suiteName: name)!
        defer { d.removePersistentDomain(forName: name) }
        try body(d)
    }

    func all() -> LiveSettings {
        var s = LiveSettings()
        for f in LiveFeature.allCases { s.set(f, true, target: Self.app) }
        return s
    }

    func report(_ rev: Int, _ states: [LiveFeature: String] = [:], reason: String = "", app: String? = nil) throws -> LiveSettingsReport {
        let features = Dictionary(uniqueKeysWithValues: LiveFeature.allCases.map {
            ($0.rawValue, ["state": states[$0] ?? "off", "reason": reason])
        })
        var o: [String: Any] = ["rev": rev, "features": features]
        o["playback_app"] = app
        return try JSONDecoder().decode(LiveSettingsReport.self, from: JSONSerialization.data(withJSONObject: o))
    }

    /// A link to a brain that supports the exchange.
    func link() throws -> LiveSettingsLink {
        var l = LiveSettingsLink()
        l.receive(try report(0))
        return l
    }

    // MARK: saved choices

    @Test func everythingIsOffWithoutSavedChoices() {
        withDefaults { d in
            d.set("gpt-6-luna", forKey: "modelFor.OpenAI")  // an installation from before the switches
            for p in BrainLaunch.builtins { #expect(LiveSettings.load(provider: p.name, from: d) == LiveSettings()) }
        }
    }

    @Test func choicesSurviveARestartAndStayWithTheirProvider() {
        withDefaults { d in
            all().save(provider: "Atomic Chat", to: d)
            #expect(LiveSettings.load(provider: "Atomic Chat", from: d) == all())
            #expect(LiveSettings.load(provider: "OpenAI", from: d).on.isEmpty)
            LiveSettings().save(provider: "Atomic Chat", to: d)
            #expect(d.object(forKey: LiveSettings.key("Atomic Chat")) == nil)
        }
    }

    @Test func damagedOrNewerChoicesLoadAsOff() {
        withDefaults { d in
            let key = LiveSettings.key("X")
            for bad: Any in ["on", ["v": 2, "on": ["live_timeline"]], ["on": ["live_timeline"]], ["v": 1, "on": true]] {
                d.set(bad, forKey: key)
                #expect(LiveSettings.load(provider: "X", from: d).on.isEmpty)
            }
            d.set(["v": 1, "on": ["live_observer", "live_playback", "new"]], forKey: key)
            #expect(LiveSettings.load(provider: "X", from: d).on.isEmpty)  // no timeline
            d.set(["v": 1, "on": ["live_playback", "live_timeline"]], forKey: key)
            #expect(LiveSettings.load(provider: "X", from: d).on == [.timeline])  // no app was allowed
        }
    }

    @Test func historyOffTakesItsDependentsAndTheyDoNotComeBack() {
        var s = all()
        s.set(.timeline, false)
        #expect(s.on == [.fastCommands] && s.playbackApp == nil)
        s.set(.timeline, true)
        #expect(s.on == [.fastCommands, .timeline])
    }

    @Test func dependentsNeedHistoryAndPlaybackNeedsAnApp() {
        var s = LiveSettings()
        s.set(.observer, true)
        s.set(.playback, true, target: Self.app)
        #expect(s.on.isEmpty)
        s.set(.timeline, true)
        s.set(.playback, true)
        #expect(s.on == [.timeline])
    }

    // MARK: what may run

    @Test func blocksByContext() {
        let s = all()
        #expect(s.allowed(in: local) == Set(LiveFeature.allCases))
        var c = local
        c.target = "com.example.other"
        #expect(s.allowed(in: c) == [.fastCommands, .timeline, .observer] && s.block(.playback, in: c) == .otherApp)
        c.target = nil
        #expect(s.block(.playback, in: c) == .noApp)
        c = local
        c.localBrain = false
        #expect(s.allowed(in: c) == [.fastCommands, .timeline])
        c = local
        c.localLive = false
        #expect(s.allowed(in: c).isEmpty)
    }

    // MARK: exchange with the brain

    @Test func wireExampleSharedWithTheBrain() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../tests/live_settings_wire.json")
        struct Wire: Decodable { var request: LiveSettingsRequest; var report: LiveSettingsReport }
        let wire = try JSONDecoder().decode(Wire.self, from: Data(contentsOf: url))
        #expect(wire.request == LiveSettingsRequest(rev: 3, on: Set(LiveFeature.allCases), playbackApp: Self.app))
        #expect(wire.report.state(.timeline) == .on && wire.report.state(.observer) == .unavailable)
        #expect(wire.report.playbackApp == Self.app)
    }

    @Test func anOlderBrainIsSentNothing() {
        var l = LiveSettingsLink()
        let sent = l.request(all(), in: local)
        #expect(sent == nil)
        let s = l.status(.timeline, all(), in: local, connected: true)
        #expect(s.level == .problem && s.text.contains("does not support"))
    }

    @Test func aChoiceIsSentOnceAndShownOnlyWhenConfirmed() throws {
        var l = try link()
        let first = l.request(all(), in: local), again = l.request(all(), in: local)
        #expect(first?.rev == 1 && again == nil)
        #expect(l.status(.timeline, all(), in: local, connected: true).level == .waiting)
        l.receive(try report(1, [.timeline: "on", .fastCommands: "ready"]))
        #expect(l.status(.timeline, all(), in: local, connected: true).level == .running)
        #expect(l.status(.fastCommands, all(), in: local, connected: true).text.contains("Starts with Live"))
        #expect(l.status(.observer, all(), in: local, connected: true).level == .problem)  // reported off
        #expect(l.status(.timeline, all(), in: local, connected: false).level == .waiting)
    }

    @Test func offIsBelievedOnlyFromAReportThatAnswersIt() throws {
        var l = try link()
        _ = l.request(all(), in: local)
        _ = l.request(LiveSettings(), in: local)  // off again before the brain answered
        #expect(l.unconfirmedOff == Set(LiveFeature.allCases))
        l.receive(try report(1))  // answers the first request
        #expect(l.unconfirmedOff == Set(LiveFeature.allCases))
        #expect(l.status(.playback, LiveSettings(), in: local, connected: true).level == .problem)
        l.receive(try report(2, [.playback: "on"], app: Self.app))  // still winding down
        #expect(l.unconfirmedOff == [.playback])
        l.receive(try report(2))
        #expect(l.unconfirmedOff.isEmpty)
        #expect(l.status(.playback, LiveSettings(), in: local, connected: true).level == .off)
    }

    @Test func anUnavailableFeatureCountsAsEnded() throws {
        var l = LiveSettingsLink()
        l.receive(try report(0, [.observer: "unavailable"], reason: "unavailable"))  // at connect, switch off
        _ = l.request(LiveSettings(), in: local)
        #expect(l.unconfirmedOff.isEmpty)
        _ = l.request(all(), in: local)
        l.receive(try report(2, [.observer: "unavailable"], reason: "unavailable"))
        _ = l.request(LiveSettings(), in: local)
        l.receive(try report(3, [.observer: "unavailable"], reason: "unavailable"))
        #expect(l.unconfirmedOff.isEmpty)
        #expect(l.status(.observer, LiveSettings(), in: local, connected: true).level == .off)
        l.receive(try report(3, [.observer: "ready"]))  // accepted is not ended
        #expect(l.unconfirmedOff == [.observer])
    }

    @Test func aBrainConfiguredOnIsToldOff() throws {
        var l = LiveSettingsLink()
        l.receive(try report(0, [.timeline: "ready"]))
        let sent = l.request(LiveSettings(), in: local)
        let r = try #require(sent)
        #expect(r.settings.values.allSatisfy { !$0 } && l.unconfirmedOff == [.timeline])
    }

    @Test func reportsFromThePastOrFutureAreIgnored() throws {
        var l = try link()
        _ = l.request(all(), in: local)
        l.receive(try report(5, [.timeline: "on"]))
        #expect(l.report?.rev == 0)
        l.receive(try report(1, [.timeline: "on"]))
        l.receive(try report(0))
        #expect(l.report?.state(.timeline) == .on)
    }

    @Test func malformedReportsDoNotDecode() {
        for bad in [#"{"rev":1,"features":{}}"#, #"{"rev":1}"#,
                    #"{"rev":1,"features":{"live_fast_commands":{"state":"paused"},"live_timeline":{"state":"off"},"live_playback":{"state":"off"},"live_observer":{"state":"off"}}}"#] {
            #expect(throws: (any Error).self) { try JSONDecoder().decode(LiveSettingsReport.self, from: Data(bad.utf8)) }
        }
    }

    @Test func missingLocalModelIsNamedAndBrainTextIsNot() throws {
        var l = try link()
        _ = l.request(all(), in: local)
        l.receive(try report(1, [.observer: "unavailable"], reason: "unavailable"))
        #expect(l.status(.observer, all(), in: local, connected: true).text.contains("local model is not available"))
        l.receive(try report(1, [.observer: "degraded"], reason: "secret text"))
        let s = l.status(.observer, all(), in: local, connected: true)
        #expect(s.level == .problem && !s.text.contains("secret"))
    }

    @Test func inputsListAppSoundOnlyWhenReported() throws {
        var l = try link()
        _ = l.request(all(), in: local)
        #expect(l.inputs(microphone: true, screen: true) { $0 } == ["Microphone", "Screen"])
        l.receive(try report(1, [.playback: "on"], app: Self.app))
        #expect(l.inputs(microphone: false, screen: true) { _ in "Player" } == ["Screen", "Sound from Player"])
    }
}
