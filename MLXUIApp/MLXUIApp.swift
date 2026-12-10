import MLXUIKit
import SwiftUI
#if DIRECT_BUILD
import MLXUIKitDirect
#endif

@main
struct MLXUIApp: App {
    @NSApplicationDelegateAdaptor private var appDelegate: MLXUIAppDelegate

    init() {
        #if DIRECT_BUILD
        MLXUIPro.install()
        #endif
    }

    var body: some Scene {
        MLXUIAppScene()
    }
}
