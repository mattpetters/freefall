import FreefallClient
import FreefallCore
import SwiftUI

/// Settings: 700 x 520, sidebar + grouped forms.
struct SettingsView: View {
    enum Pane: String, CaseIterable, Identifiable {
        case general = "General", voice = "Voice", live = "Live", models = "Models", safety = "Safety", shortcuts = "Shortcuts", privacy = "Privacy", about = "About"
        var id: String { rawValue }
        var icon: (String, Color) {
            switch self {
            case .general: return ("gearshape.fill", .gray)
            case .voice: return ("mic.fill", P.canopy)
            case .live: return ("waveform", P.canopy)
            case .models: return ("cpu", P.sky)
            case .safety: return ("shield.fill", P.hold)
            case .shortcuts: return ("command", .gray)
            case .privacy: return ("lock.fill", P.landed)
            case .about: return ("info", .gray)
            }
        }
    }

    @ObservedObject var state: AppState
    @State var pane: Pane? = .general

    var body: some View {
        NavigationSplitView {
            List(Pane.allCases, selection: $pane) { p in
                Label {
                    Text(p.rawValue).font(T.body)
                } icon: {
                    Image(systemName: p.icon.0).font(.system(size: 10, weight: .semibold)).foregroundStyle(.white)
                        .frame(width: 20, height: 20)
                        .background(RoundedRectangle(cornerRadius: 5).fill(p.icon.1.opacity(0.85)))
                }
                .tag(p)
            }
            .navigationSplitViewColumnWidth(170)
        } detail: {
            Group {
                switch pane ?? .general {
                case .general: general
                case .models: models
                case .safety: safety
                case .privacy: privacy
                case .shortcuts: shortcuts
                case .voice: voice
                case .live: live
                case .about: about
                }
            }
            .formStyle(.grouped)
            .toggleStyle(CanopySwitch())
            .safeAreaInset(edge: .top, spacing: 0) {
                Text((pane ?? .general).rawValue).font(T.title).foregroundStyle(P.ink)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 20).padding(.top, 14)
            }
        }
        .tint(P.canopy)
        .frame(width: 700, height: 520)
    }

    var general: some View {
        Form {
            Section(header: FormHeader("Behaviour")) {
                LabeledContent("Input mode") {
                    ModeSegments(mode: $state.mode, driveAllowed: state.driveConsent).frame(width: 250)
                }
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Speed")
                        Spacer()
                        Text("Careful").font(T.caption).foregroundStyle(P.ink3)
                        Slider(value: $state.speed, in: 0...1, step: 0.5).frame(width: 150)
                        Text("Fast").font(T.caption).foregroundStyle(P.ink3)
                    }
                    Text("Careful waits for the screen to settle after every step.").font(T.callout).foregroundStyle(P.ink2)
                }
                Toggle("Show the buddy", isOn: $state.showBuddy)
                Toggle(isOn: $state.followCursor) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Follow my cursor when idle")
                        Text("Off: rests at the top of the screen and moves only to show a click.").font(T.callout).foregroundStyle(P.ink2)
                    }
                }
            }
            safetySection
            brainSection
        }
    }

    var safetySection: some View {
        Section(header: FormHeader("Safety")) {
            Toggle("Confirm before sending, deleting or paying", isOn: $state.confirmRisky)
            Stepper(value: $state.countdown, in: 1...10) {
                HStack { Text("Countdown"); Spacer(); Text("\(state.countdown) s").font(T.mono.monospacedDigit()).foregroundStyle(P.ink2) }
            }
            Toggle(isOn: $state.driveConsent) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Allow Drive mode")
                    Text("Drive uses your real mouse and keyboard. Press Esc twice to stop.").font(T.callout).foregroundStyle(P.ink2)
                }
            }
            LabeledContent("Stop") { Text("Esc twice, always on").foregroundStyle(P.ink2) }
        }
    }

    var brainSection: some View {
        Section(header: FormHeader("Brain")) {
            LabeledContent("Brain") {
                HStack(spacing: 8) {
                    statusDot
                    TextField("", text: $state.brainURL).font(T.mono).textFieldStyle(.roundedBorder).frame(width: 230)
                    if case .unreachable = state.status { Button("Retry") { state.connect() } }
                }
            }
            if let note = state.brainNote {
                Text(note).font(T.callout).foregroundStyle(P.ink2).textSelection(.enabled)
            }
            Toggle(isOn: $state.autoStartBrain) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Start the brain automatically")
                    Text("When nothing answers at a local brain URL, Freefall starts one with your model and keys.")
                        .font(T.callout).foregroundStyle(P.ink2)
                }
            }
            LabeledContent("Provider and model") {
                HStack {
                    Picker("", selection: Binding(get: { state.provider }, set: { name in
                        state.pick(provider: name)
                        state.brainSettingsChanged()
                    })) {
                        ForEach(BrainLaunch.providers, id: \.name) { Text($0.name).tag($0.name) }
                    }.labelsHidden().frame(width: 110)
                    TextField("", text: $state.model).font(T.mono).textFieldStyle(.roundedBorder).frame(width: 130)
                        .onSubmit { state.brainSettingsChanged() }
                }
            }
            if BrainLaunch.provider(named: state.provider).isServer {
                ServerFields(state: state).id(state.provider)
            }
            ProviderControls(state: state).id(state.provider)
        }
    }

    var statusDot: some View {
        let (text, color): (String, Color) = {
            switch state.status {
            case .connected: return ("Connected", P.landed)
            case .connecting: return ("Connecting", P.hold)
            case .unreachable: return ("Not reachable", P.cutaway)
            case .off: return ("Not connected", P.ink3)
            }
        }()
        return HStack(spacing: 5) {
            Circle().fill(color).frame(width: 6, height: 6)
            Text(text).font(T.caption).foregroundStyle(P.ink2)
        }
    }

    @State var keyDraft = ""
    @State var keyAccount = "OPENAI_API_KEY"
    @State var keySaved = false
    @State var replacing = false
    @State var saveFailed = false

    var models: some View {
        Form {
            brainSection
            Section(header: FormHeader("API keys")) {
                Picker("Key", selection: $keyAccount) {
                    ForEach(BrainLaunch.keyAccounts, id: \.self) { Text($0).font(T.mono) }
                }
                .onChange(of: keyAccount) { _, _ in
                    replacing = false
                    saveFailed = false
                    keyDraft = ""
                }
                if KeychainStore.has(account: keyAccount) && !replacing {
                    LabeledContent("Saved in Keychain") {
                        Button("Replace") { replacing = true }
                    }
                } else {
                    HStack {
                        SecureField("Paste the key", text: $keyDraft)
                        Button("Save") {
                            saveFailed = !KeychainStore.save(keyDraft.trimmingCharacters(in: .whitespacesAndNewlines), account: keyAccount)
                            guard !saveFailed else { return }
                            replacing = false
                            keyDraft = ""
                            keySaved.toggle()
                            state.brainSettingsChanged()
                        }.disabled(keyDraft.isEmpty)
                    }
                }
                if saveFailed { Text("Could not save to Keychain. Try again.").foregroundStyle(.red) }
                Text("Freefall stores keys in your login Keychain and uses them to authenticate with the selected services. Only the brain started on this Mac receives keys from the app. Saving a key or changing the model restarts that brain. A brain you start yourself, or a remote one, uses its own environment.")
                    .font(T.callout).foregroundStyle(P.ink2)
            }
            .id(keySaved)
        }
    }

    var safety: some View { Form { safetySection } }

    var privacy: some View {
        Form {
            Section(header: FormHeader("What the model sees")) {
                Toggle("Let the model see Freefall", isOn: $state.letModelSeeFreefall)
                Text("Off: the buddy, pills and popover are hidden from screen capture.").font(T.callout).foregroundStyle(P.ink2)
            }
            Section(header: FormHeader("Permissions")) {
                permissionRow("Screen Recording", CGPreflightScreenCaptureAccess(), "Privacy_ScreenCapture")
                permissionRow("Accessibility", AXIsProcessTrusted(), "Privacy_Accessibility")
                permissionRow("Microphone", MicStreamer.permission == .authorized, "Privacy_Microphone")
            }
        }
    }

    func permissionRow(_ name: String, _ ok: Bool, _ pane: String) -> some View {
        LabeledContent(name) {
            HStack {
                Image(systemName: ok ? "checkmark.circle.fill" : "circle").foregroundStyle(ok ? P.landed : P.ink3)
                Button("Open") { PermissionsModel.open(pane) }
            }
        }
    }

    var shortcuts: some View {
        Form {
            Section(header: FormHeader("Keys")) {
                LabeledContent("Push to talk") { Keycap(text: "⌃Space") }
                LabeledContent("Stop everything") { Keycap(text: "Esc Esc") }
                LabeledContent("Confirm / cancel") { HStack { Keycap(text: "Return"); Keycap(text: "Esc") } }
            }
        }
    }

    var voice: some View {
        Form {
            Section(header: FormHeader("Voice")) {
                LabeledContent("Microphone") { Text("System default").foregroundStyle(P.ink2) }
                LabeledContent("Format") { Text("24 kHz mono, 40 ms chunks").font(T.mono).foregroundStyle(P.ink2) }
                Text("The microphone opens only while you hold the talk keys.").font(T.callout).foregroundStyle(P.ink2)
            }
        }
    }

    var live: some View {
        Form {
            Section(header: FormHeader("Inputs in use")) {
                LabeledContent(state.activeInputs.isEmpty ? "None" : state.activeInputs.joined(separator: ", ")) {
                    Button("Stop") { state.stopInputs() }.disabled(!state.live && !state.listening && state.current == nil)
                }
                Text("Stop ends Live, the microphone and any running action. Esc twice does the same. The brain sees the screen while Freefall is connected.")
                    .font(T.callout).foregroundStyle(P.ink2)
            }
            Section(header: FormHeader("Experiments for \(state.provider)")) {
                ForEach(LiveFeature.allCases, id: \.self) { experiment($0) }
                Button("Turn off all experiments") { state.turnOffExperiments() }
                    .disabled(state.liveSettings.on.isEmpty && state.liveLink.unconfirmedOff.isEmpty)
                Text("Off by default and saved for each provider. Turning one off ends its work and clears what it kept. None of them changes your provider.")
                    .font(T.callout).foregroundStyle(P.ink2)
            }
        }
    }

    func experiment(_ f: LiveFeature) -> some View {
        let status = state.liveStatus(f)
        let on = state.liveSettings.on.contains(f)
        let color: Color = [.off: P.ink3, .waiting: P.hold, .running: P.landed, .problem: P.cutaway][status.level] ?? P.ink3
        return Toggle(isOn: Binding(get: { on }, set: { state.setLiveFeature(f, $0) })) {
            VStack(alignment: .leading, spacing: 2) {
                Text(f.title)
                Text(f.detail).font(T.callout).foregroundStyle(P.ink2)
                if f == .playback, on, let app = state.liveSettings.playbackApp {
                    Text("Allowed app: \(AppState.appName(app))").font(T.callout).foregroundStyle(P.ink2)
                }
                if !status.text.isEmpty {
                    HStack(spacing: 5) {
                        Circle().fill(color).frame(width: 6, height: 6)
                        Text(status.text).font(T.caption).foregroundStyle(P.ink2)
                    }
                }
            }
        }
        .disabled(!on && state.liveSettings.block(f, in: state.liveContext) != nil)
    }

    var about: some View {
        Form {
            Section {
                HStack(spacing: 12) {
                    DropMark(size: 36)
                    VStack(alignment: .leading) {
                        Text("Freefall").font(T.title)
                        Text("Version \(Freefall.version). Open source, model-agnostic.").font(T.callout).foregroundStyle(P.ink2)
                    }
                }
            }
        }
    }
}
