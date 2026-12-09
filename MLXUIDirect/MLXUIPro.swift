import MLXUIKit

public enum MLXUIPro {
    public static func install() {
        DirectCapabilities.install(DirectCapabilities(
            tools: { DirectTools.all() },
            disabledByDefault: DirectTools.disabledByDefault,
            runTransform: FencedRunner.runTransform,
            runImprovise: FencedRunner.runImprovise,
            undoImprovise: FencedRunner.undo
        ))
    }
}
