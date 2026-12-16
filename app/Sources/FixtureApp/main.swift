import AppKit
import SwiftUI

// FixtureApp: a tiny, deterministic target for Freefall's input tests.
// A search field, a Search button, a result label, and a Send button that asks
// for confirmation. Every control has an accessibility identifier so tests can
// read state back through AX. It never activates itself, so tests can prove
// that input reaches it while another app stays frontmost.

final class FixtureModel: ObservableObject {
    @Published var query = ""
    @Published var result = "No search yet"
    @Published var sendState = "Not sent"
    @Published var confirming = false
    @Published var searches = 0
    @Published var results: [String] = []
    @Published var opened = "Nothing opened"

    func search() {
        searches += 1
        result = query.isEmpty ? "Type something first" : "Results for \(query)"
        results = query.isEmpty ? [] : (1...3).map { "\(query) result \($0)" }
        opened = "Nothing opened"
    }
}

struct FixtureView: View {
    @ObservedObject var model: FixtureModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Fixture").font(.system(size: 20, weight: .semibold))
            HStack(spacing: 8) {
                TextField("Search", text: $model.query)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("search-field")
                    .onSubmit { model.search() }
                Button("Search") { model.search() }
                    .keyboardShortcut(.defaultAction)
                    .accessibilityIdentifier("search-button")
            }
            Text(model.result)
                .font(.system(size: 14, design: .monospaced))
                .accessibilityIdentifier("result-label")
            // Search results: a list to point at ("open the second result").
            ForEach(Array(model.results.enumerated()), id: \.offset) { i, r in
                Button(r) { model.opened = "Opened \(r)" }
                    .buttonStyle(.link)
                    .accessibilityIdentifier("result-\(i + 1)")
            }
            Text(model.opened)
                .font(.system(size: 12))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("opened-label")
            Divider()
            HStack(spacing: 8) {
                Button("Send") { model.confirming = true }
                    .accessibilityIdentifier("send-button")
                Text(model.sendState)
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("send-state")
            }
            if model.confirming {
                HStack(spacing: 8) {
                    Text("Send this message?")
                    Button("Confirm") {
                        model.sendState = "Sent"
                        model.confirming = false
                    }.accessibilityIdentifier("confirm-send")
                    Button("Cancel") {
                        model.sendState = "Cancelled"
                        model.confirming = false
                    }.accessibilityIdentifier("cancel-send")
                }
            }
            Spacer(minLength: 0)
        }
        .padding(20)
        .frame(width: 420, height: 340, alignment: .topLeading)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    let model = FixtureModel()
    let scenario: ScenarioModel?
    var window: NSWindow?

    init(scenario: ScenarioModel?) { self.scenario = scenario }

    func installMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quit FixtureApp", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        main.addItem(appItem)
        let editItem = NSMenuItem()
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = edit
        main.addItem(editItem)
        NSApp.mainMenu = main
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        installMenu()
        startEventLog()
        let w = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 420, height: 340),
            styleMask: [.titled, .closable, .miniaturizable], backing: .buffered, defer: false)
        w.title = "FixtureApp"
        if let scenario {
            w.contentView = NSHostingView(rootView: ScenarioView(model: scenario))
        } else {
            w.contentView = NSHostingView(rootView: FixtureView(model: model))
        }
        w.isReleasedWhenClosed = false
        if let screen = NSScreen.main {
            // bottom-right corner of the main screen, away from where people work
            let f = screen.visibleFrame
            w.setFrameOrigin(NSPoint(x: f.maxX - 460, y: f.minY + 40))
        }
        // On every Space (also next to full-screen apps), so tests do not depend
        // on which Space the user is in. Show without activating: tests run
        // while another app stays frontmost.
        w.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        w.orderFront(nil)
        window = w
        if let scenario, let view = w.contentView {
            // A covered window gets no display refreshes. Not .floating: the client
            // captures and clicks only windows at the normal level.
            w.orderFrontRegardless()
            scenario.start(in: view)
        }
        FileHandle.standardError.write(Data("FixtureApp: window at \(w.frame) visible=\(w.isVisible)\n".utf8))
        if ProcessInfo.processInfo.environment["FIXTURE_ACTIVATE"] == "1" {
            NSApp.activate(ignoringOtherApps: true)
            w.makeKeyAndOrderFront(nil)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) { log("terminating") }

    /// FIXTURE_LOG=1: log every input event the app receives (stderr), so
    /// tests can see what reached it and how.
    func startEventLog() {
        guard ProcessInfo.processInfo.environment["FIXTURE_LOG"] == "1" else { return }
        NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp, .flagsChanged, .leftMouseDown, .leftMouseUp, .rightMouseDown, .scrollWheel, .mouseMoved]) { e in
            var s = "event \(e.type.rawValue) win=\(e.windowNumber) loc=\(e.locationInWindow) mods=0x\(String(e.modifierFlags.rawValue, radix: 16))"
            if e.type == .keyDown || e.type == .keyUp { s += " key=\(e.keyCode) chars=\(e.characters ?? "")" }
            self.log(s)
            return e
        }
        NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: nil, queue: nil) { _ in
            self.log("window will close\n" + Thread.callStackSymbols.prefix(12).joined(separator: "\n"))
        }
    }

    func log(_ s: String) { FileHandle.standardError.write(Data("FixtureApp: \(s)\n".utf8)) }
}

let options = UserDefaults.standard  // includes the launch arguments -scenario FILE -events FILE
var scenario: ScenarioModel?
if let path = options.string(forKey: "scenario"), let events = options.string(forKey: "events") {
    do {
        scenario = try ScenarioModel(path: path, eventsPath: events)
    } catch {
        FileHandle.standardError.write(Data("FixtureApp: cannot load scenario: \(error)\n".utf8))
        exit(2)
    }
}
let app = NSApplication.shared
let delegate = AppDelegate(scenario: scenario)
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
