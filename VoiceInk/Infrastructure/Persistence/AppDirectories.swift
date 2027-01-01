import Foundation

enum AppDirectories {
    static let downloads = AppIdentifiers.appSupportDirectory

    static let data: URL = {
        #if DEBUG
        return downloads.appendingPathComponent("Debug", isDirectory: true)
        #else
        return downloads
        #endif
    }()

    static let recordings = data.appendingPathComponent("Recordings", isDirectory: true)
}
