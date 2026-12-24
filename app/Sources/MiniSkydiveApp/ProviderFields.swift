import MiniSkydiveKit
import SwiftUI

/// Provider and model choice, shared by Settings and the floating bar's quick drawer.
struct ProviderPicker: View {
    @ObservedObject var vm: MiniSkydiveViewModel

    var body: some View {
        Picker("Provider", selection: Binding(
            get: { vm.llmDialect },
            set: { vm.llmDialect = $0; vm.providerChanged() }
        )) {
            Section("Subscription") {
                Text("Codex (ChatGPT)").tag("codex")
                Text("Claude Code").tag("claude_code")
                Text("Antigravity").tag("antigravity")
            }
            Section("API key") {
                Text("HTTP VLM").tag("deepseek")
                Text("OpenAI Realtime").tag("openai_realtime")
                Text("Gemini Live").tag("gemini_live")
            }
        }
        .pickerStyle(.menu)
    }
}

struct AgentModelPicker: View {
    @ObservedObject var vm: MiniSkydiveViewModel
    let title: String
    let smart: Bool

    private var selection: Binding<String> { smart ? $vm.agentSmartModel : $vm.agentFastModel }
    private var fallback: String { smart ? vm.agentModels.defaultSmart : vm.agentModels.defaultFast }

    var body: some View {
        Picker(title, selection: selection) {
            Text(fallback.isEmpty ? "Default" : "Default (\(fallback))").tag("")
            // A saved model stays selectable while the list loads, or when the account no longer offers it.
            if !selection.wrappedValue.isEmpty, !vm.agentModels.models.contains(selection.wrappedValue) {
                Text(selection.wrappedValue).tag(selection.wrappedValue)
            }
            ForEach(vm.agentModels.models, id: \.self) { Text($0).tag($0) }
        }
        .pickerStyle(.menu)
    }
}

struct AgentStatusLine: View {
    @ObservedObject var vm: MiniSkydiveViewModel

    var body: some View {
        if vm.isLoadingAgentModels {
            Text("Loading models…").foregroundStyle(.secondary)
        } else if let error = vm.agentModels.error {
            Text(error).foregroundStyle(.red)
        } else {
            Text("Uses your own sign-in and plan limits. No API key.").foregroundStyle(.secondary)
        }
    }
}
