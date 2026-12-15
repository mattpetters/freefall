import AppKit
import ApplicationServices
import FreefallCore

/// Pin a visual decision to the exact process and Accessibility field it describes.
/// Read and re-check on the executor queue. Never send field contents to the brain.
final class InputFocus {
    private var field: AXNode?
    private var expected: String?
    private var preparedAt: TimeInterval = 0
    private var pendingSubmit = false
    private var navigation = false

    static func addressField(bundle: String, identifier: String, label: String) -> Bool {
        if bundle == "company.thebrowser.dia" {
            return ["commandBarTextField", "navigationBarAssistantBarTextField"].contains(identifier)
        }
        let browsers = ["com.apple.Safari", "com.google.Chrome", "org.mozilla.firefox",
                        "com.microsoft.edgemac", "com.brave.Browser", "company.thebrowser.Browser"]
        return browsers.contains(bundle) && (identifier == "WEB_BROWSER_ADDRESS_AND_SEARCH_FIELD"
            || ["address and search bar", "smart search field", "address bar", "search or enter address"]
                .contains(label.lowercased()))
    }

    func prepare(appName: String, text: String, navigation: Bool) -> String {
        field = nil
        expected = nil
        guard let app = Apps.frontmost, app.processIdentifier != getpid() else { return "no_foreground_window" }
        guard appName.isEmpty || Apps.find(appName)?.processIdentifier == app.processIdentifier
        else { return "foreground_changed" }
        guard let node = AXNode.application(pid: app.processIdentifier).focused else { return "no_focused_control" }
        guard node.pid == app.processIdentifier else { return "focus_owner_changed" }
        guard !node.isSecure else { return "protected_field" }
        guard node.isText, node.enabled else { return "control_not_editable" }
        if navigation && !Self.addressField(bundle: app.bundleIdentifier ?? "", identifier: node.identifier, label: node.label) {
            return "address_bar_required"
        }
        self.navigation = navigation
        field = node
        expected = text
        preparedAt = ProcessInfo.processInfo.systemUptime
        pendingSubmit = false
        return "ready"
    }

    /// Read-only corroboration. permits repeats the check immediately before Return.
    func matchesPendingURL(pid: pid_t) -> Bool {
        guard pendingSubmit, navigation, let field, field.pid == pid,
              let expected, !expected.isEmpty, ProcessInfo.processInfo.systemUptime - preparedAt < 15,
              let now = AXNode.application(pid: pid).focused, !now.isSecure,
              CFEqual(now.element, field.element), now.value == expected else { return false }
        return true
    }

    func permits(_ command: Command, executor: Executor) -> Bool {
        switch command {
        case .type(let text):
            guard text == expected, !pendingSubmit else { return false }
            pendingSubmit = true
        case .press(let keys) where keys == ["return"] && pendingSubmit:
            guard let expected, !expected.isEmpty, let value = field?.value,
                  navigation ? value == expected : value.contains(expected) else { return false }
            self.expected = nil
            pendingSubmit = false
        default:
            return true
        }
        guard ProcessInfo.processInfo.systemUptime - preparedAt < 15, let field,
              let app = Apps.frontmost, app.processIdentifier == field.pid,
              executor.mode == .drive || executor.targetPID(at: nil) == field.pid,
              let now = AXNode.application(pid: field.pid).focused,
              !now.isSecure, CFEqual(now.element, field.element) else { return false }
        return true
    }
}
