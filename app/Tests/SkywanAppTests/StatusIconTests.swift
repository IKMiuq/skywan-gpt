import AppKit
import Testing
@testable import SkywanApp

/// The menu-bar image must follow the system appearance in both states.
@Suite struct StatusIconTests {
    @Test func menuBarIconIsTemplateIdleAndRunning() {
        #expect(StatusIcon.image(running: false).isTemplate)
        #expect(StatusIcon.image(running: true).isTemplate)
    }
}
