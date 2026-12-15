import FreefallCore
import FreefallClient
import SwiftUI

struct ProviderControls: View {
    @ObservedObject var state: AppState
    @State private var adding = false
    @State private var title = ""
    @State private var address = ""
    @State private var model = ""
    @State private var secret = ""
    @State private var error = ""
    @State private var liveModel = ""
    @State private var removing = false

    private var selected: BrainLaunch.Provider { BrainLaunch.provider(named: state.provider) }
    private var transport: String {
        if state.liveProvider == "local" || state.liveProvider.hasPrefix("local:") { return "local" }
        if state.liveProvider.hasPrefix("profile-realtime:") { return "profile-realtime" }
        return state.liveProvider.hasPrefix("gemini") ? "gemini-live" : "openai-realtime"
    }

    var body: some View {
        HStack {
            Button("Add provider…") { adding = true }
            if selected.vendor == "profile" {
                Button("Remove provider…", role: .destructive) { removing = true }
            }
        }
        .confirmationDialog("Remove this profile and its saved key?", isPresented: $removing) {
            Button("Remove", role: .destructive) {
                let old = selected
                if let account = old.keyAccount, KeychainStore.has(account: account),
                   !KeychainStore.delete(account: account) { state.serverNote = "Keychain deletion failed"; return }
                state.pick(provider: "Custom server")
                ProviderProfile.saved.removeAll { $0.name == old.name }
                UserDefaults.standard.removeObject(forKey: "modelFor." + old.name)
                UserDefaults.standard.removeObject(forKey: "transportFor." + old.name)
                UserDefaults.standard.removeObject(forKey: LiveSettings.key(old.name))
                state.brainSettingsChanged()
            }
        }
        .sheet(isPresented: $adding) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Add a Chat Completions provider").font(.headline)
                Text("Use a vision model with tool calling. Hosted providers receive requests and screenshots.")
                TextField("Provider name", text: $title)
                TextField("HTTPS API base URL including version", text: $address)
                TextField("Model ID, or leave blank for discovery", text: $model)
                SecureField("Bearer key, if required", text: $secret)
                if !error.isEmpty { Text(error).foregroundStyle(.red) }
                HStack {
                    Spacer()
                    Button("Cancel") { adding = false }.keyboardShortcut(.cancelAction)
                    Button("Save and select", action: add).keyboardShortcut(.defaultAction)
                }
            }.padding(24).frame(width: 455).onDisappear { secret = ""; error = "" }
        }
        Picker("Live connection", selection: Binding(get: { transport }, set: { value in
            let spec: String
            switch value {
            case "local": spec = "local"
            case "gemini-live": spec = LiveProviders.appDefault
            case "profile-realtime": spec = "profile-realtime:" + state.model
            default: spec = "openai-realtime:gpt-realtime-2.1"
            }
            liveModel = String(spec.split(separator: ":", maxSplits: 1).last ?? "")
            state.setLiveTransport(spec)
        })) {
            if selected.isServer { Text("Selected planner · HTTP").tag("local") }
            if selected.vendor == "profile" {
                Text("Profile · Realtime WebSocket").tag("profile-realtime")
            }
            Text("OpenAI Realtime · WebSocket").tag("openai-realtime")
            Text("Gemini Live · WebSocket").tag("gemini-live")
        }
        if transport != "local" {
            TextField("Realtime model", text: $liveModel)
                .onAppear { liveModel = String(state.liveProvider.split(separator: ":", maxSplits: 1).last ?? "") }
                .onSubmit {
                    let id = liveModel.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !id.isEmpty { state.setLiveTransport(transport + ":" + id) }
                }
            if transport == "profile-realtime" {
                Text("Requires the OpenAI Realtime protocol at this endpoint’s /realtime path. Press Return to apply a realtime model ID.").font(.caption)
            }
            Text("Realtime sends microphone audio and screen frames to the selected Live service. Set its key under API keys.").font(.caption)
        } else if BrainLaunch.localEndpoint(state.serverURL(selected)) == nil {
            Text("The hosted planner receives accepted prompts and screenshots. Speech and routing use the brain’s configured services.").font(.caption)
        }
    }

    private func add() {
        guard let profile = ProviderProfile(name: title, address: address, model: model),
              !BrainLaunch.providers.contains(where: { $0.name.lowercased() == profile.name.lowercased() }) else {
            error = "Use a unique name and an HTTPS or loopback URL without credentials, query or fragment."
            return
        }
        let key = secret.trimmingCharacters(in: .whitespacesAndNewlines)
        guard key.isEmpty || KeychainStore.save(key, account: profile.account) else {
            error = "Could not save the key to Keychain."
            return
        }
        ProviderProfile.saved.append(profile)
        state.pick(provider: profile.name)
        title = ""; address = ""; model = ""; secret = ""; adding = false
        state.brainSettingsChanged()
    }
}
