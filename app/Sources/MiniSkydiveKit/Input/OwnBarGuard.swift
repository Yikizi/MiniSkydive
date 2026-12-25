import AppKit

/// Keeps the agent's own input out of MiniSkydive's floating bar.
///
/// The bar is left out of the screenshots, so the model cannot know it is there: a click meant for the app
/// underneath landed on the bar, gave it the keyboard, and the text typed next went into the bar's own field.
/// While the agent acts, clicks pass through the bar, and before it types the bar gives the keyboard back.
@MainActor
public final class OwnBarGuard {
    private weak var panel: NSPanel?
    /// False when the model is allowed to see (and so use) MiniSkydive's windows.
    private let isHiddenFromModel: () -> Bool
    private var depth = 0

    public init(panel: NSPanel, isHiddenFromModel: @escaping () -> Bool) {
        self.panel = panel
        self.isHiddenFromModel = isHiddenFromModel
    }

    public func attach(to executor: QuartzActionExecutor) {
        executor.willInject = { [weak self] action in await self?.begin(action) }
        executor.didInject = { [weak self] _ in await self?.end() }
    }

    func begin(_ action: WireGUIAction) async {
        depth += 1
        guard isHiddenFromModel(), let panel, panel.isVisible else { return }
        switch action {
        case .typeText, .press:
            guard panel.isKeyWindow else { return }
            // A non-activating panel only hands the keyboard back to the active app by leaving the screen.
            panel.orderOut(nil)
            panel.orderFrontRegardless()
        default:
            panel.ignoresMouseEvents = true
        }
        try? await Task.sleep(nanoseconds: 40_000_000)  // the window server applies either change asynchronously
    }

    func end() async {
        if panel?.ignoresMouseEvents == true {
            try? await Task.sleep(nanoseconds: 40_000_000)  // let the last event reach its window first
        }
        depth -= 1
        if depth == 0 { panel?.ignoresMouseEvents = false }
    }
}
