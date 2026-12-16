import AppKit
import SwiftUI

// Scripted screens for scripts/live_eval. Only with -scenario FILE; without it
// FixtureApp is the plain search window.
//
//   -scenario FILE   first screen and timed changes (JSON, see Scenario)
//   -events FILE     what this app handled and presented, one JSON line each
//
// The run starts when FILE.go appears. It holds a host time in nanoseconds, and
// change times count from there. Host time is mach_absolute_time, the same clock
// as Python's time.monotonic(), so no clock conversion is needed on one Mac.

struct Tile: Codable, Equatable, Identifiable {
    var id: String
    var label: String
    var col: Int
    var row: Int
}

struct Scenario: Codable {
    struct Screen: Codable {
        var view: String  // tiles | light | meter | scroll
        var tiles: [Tile]?
        var light: String?
        var meter: Int?
        var start_row: Int?
    }
    struct Change: Codable {
        var at_us: UInt64
        var tiles: [Tile]?
        var light: String?
        var meter: Int?
    }
    var screen: Screen
    var changes: [Change]
}

func hostNanos() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

final class ScenarioModel: NSObject, ObservableObject {
    @Published var screen: Scenario.Screen
    @Published var chosen = "Nothing chosen"
    @Published var offset = 0.0
    private let scenario: Scenario
    private let goPath: String
    private let events: FileHandle
    private var poll: Timer?
    private var timers: [DispatchSourceTimer] = []
    private var link: CADisplayLink?
    private var unpresented: [Int] = []

    init(path: String, eventsPath: String) throws {
        scenario = try JSONDecoder().decode(Scenario.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        screen = scenario.screen
        goPath = path + ".go"
        FileManager.default.createFile(atPath: eventsPath, contents: nil)
        events = try FileHandle(forWritingTo: URL(fileURLWithPath: eventsPath))
    }

    func log(_ kind: String, at ns: UInt64 = hostNanos(), _ fields: [String: Any] = [:]) {
        var line = fields
        line["kind"] = kind
        line["host_ns"] = ns
        guard var data = try? JSONSerialization.data(withJSONObject: line) else { return }
        data.append(0x0A)
        events.write(data)
    }

    func start(in view: NSView) {
        let l = view.displayLink(target: self, selector: #selector(frame(_:)))
        l.isPaused = true
        l.add(to: .main, forMode: .common)
        link = l
        log("ready")
        poll = Timer.scheduledTimer(withTimeInterval: 0.005, repeats: true) { [weak self] _ in self?.checkGo() }
    }

    private func checkGo() {
        guard let text = try? String(contentsOfFile: goPath, encoding: .utf8), text.hasSuffix("\n"),
              let base = UInt64(text.dropLast()) else { return }
        poll?.invalidate()
        log("go", ["base_ns": base, "late": hostNanos() > base])
        for (i, change) in scenario.changes.enumerated() {
            let t = DispatchSource.makeTimerSource(flags: .strict, queue: .main)
            t.schedule(deadline: DispatchTime(uptimeNanoseconds: base + change.at_us * 1000), leeway: .nanoseconds(0))
            t.setEventHandler { [weak self] in self?.apply(i) }
            t.resume()
            timers.append(t)
        }
    }

    private func apply(_ i: Int) {
        let c = scenario.changes[i]
        var next = screen
        next.tiles = c.tiles ?? next.tiles
        next.light = c.light ?? next.light
        next.meter = c.meter ?? next.meter
        screen = next
        log("applied", ["change": i])
        unpresented.append(i)
        link?.isPaused = false
    }

    /// The first display refresh after a change. targetTimestamp is when that
    /// refresh is due on the display: a presentation estimate, good to a frame.
    @objc private func frame(_ l: CADisplayLink) {
        for i in unpresented {
            log("changed", at: UInt64(l.targetTimestamp * 1e9), ["change": i])
        }
        unpresented = []
        l.isPaused = true
    }

    func choose(_ tile: Tile) {
        log("chosen", ["tile": tile.id])
        chosen = "Chose \(tile.id)"
    }

    func scrolled(to y: Double) {
        guard abs(y - offset) >= 0.5 else { return }
        offset = y
        log("scrolled", ["offset": y])
    }
}

private extension View {
    /// Before macOS 15 nothing is reported, and run.py then fails the trial as a harness error.
    @ViewBuilder func onScroll(_ report: @escaping (Double) -> Void) -> some View {
        if #available(macOS 15, *) {
            onScrollGeometryChange(for: Double.self, of: { $0.contentOffset.y }) { _, y in report(y) }
        } else {
            self
        }
    }
}

struct ScenarioView: View {
    @ObservedObject var model: ScenarioModel
    private let colors: [String: Color] = ["red": .red, "green": .green, "blue": .blue, "yellow": .yellow]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            switch model.screen.view {
            case "tiles": tiles
            case "light": light
            case "meter": meter
            default: list
            }
            Spacer(minLength: 0)
            Text(model.chosen).font(.system(size: 12)).foregroundStyle(.secondary)
                .accessibilityIdentifier("chosen-label")
        }
        .padding(20)
        .frame(width: 420, height: 340, alignment: .topLeading)
    }

    private var tiles: some View {
        ZStack(alignment: .topLeading) {
            ForEach(model.screen.tiles ?? []) { t in
                Button { model.choose(t) } label: { Text(t.label).frame(width: 150, height: 44) }
                    .accessibilityIdentifier("tile-\(t.id)")
                    .offset(x: Double(t.col) * 195, y: Double(t.row) * 80)
            }
        }
        .frame(width: 380, height: 240, alignment: .topLeading)
    }

    // Light and meter are pixels only. Accessibility would hand an agent the
    // answer as text. Their truth is in the events file.
    private var light: some View {
        RoundedRectangle(cornerRadius: 16)
            .fill(colors[model.screen.light ?? ""] ?? .gray)
            .frame(width: 380, height: 220)
            .accessibilityHidden(true)
    }

    private var meter: some View {
        let level = model.screen.meter ?? 0
        return VStack(alignment: .leading, spacing: 16) {
            Text("\(level)").font(.system(size: 96, weight: .bold, design: .monospaced))
            ZStack(alignment: .leading) {
                Rectangle().fill(.gray.opacity(0.3)).frame(width: 380, height: 40)
                Rectangle().fill(.orange).frame(width: 3.8 * Double(level), height: 40)
            }
        }
        .accessibilityHidden(true)
    }

    private var list: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(0..<80) { i in
                        Text("Row \(i)").frame(width: 360, height: 28, alignment: .leading).id(i)
                    }
                }
            }
            .onScroll { model.scrolled(to: $0) }
            .accessibilityIdentifier("list")
            .frame(width: 380, height: 260)
            .onAppear { DispatchQueue.main.async { proxy.scrollTo(model.screen.start_row ?? 30, anchor: .top) } }
        }
    }
}
