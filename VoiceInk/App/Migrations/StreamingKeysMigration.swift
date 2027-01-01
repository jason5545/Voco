import Foundation

enum StreamingKeysMigration {
    // Run before services load model selections or decode saved modes.
    static func migrateSonioxV6(defaults: UserDefaults = .standard) {
        // The catalog has one entry for both async and realtime; the realtime toggle
        // selects stt-rt-v6 when recording starts.
        let legacyModels: Set<String> = ["stt-async-v5", "stt-rt-v5"]
        if let selected = defaults.string(forKey: "CurrentTranscriptionModel"),
            legacyModels.contains(selected)
        {
            defaults.set("stt-async-v6", forKey: "CurrentTranscriptionModel")
        }

        for key in ["modeConfigurationsV2", "powerModeConfigurationsV2"] {
            guard let data = defaults.data(forKey: key),
                var configs = (try? JSONSerialization.jsonObject(with: data)) as? [[String: Any]]
            else { continue }
            var changed = false
            for index in configs.indices {
                for field in ["selectedTranscriptionModelName", "selectedWhisperModel"] {
                    guard let selected = configs[index][field] as? String,
                        legacyModels.contains(selected)
                    else { continue }
                    configs[index][field] = "stt-async-v6"
                    changed = true
                }
            }
            if changed, let updated = try? JSONSerialization.data(withJSONObject: configs) {
                defaults.set(updated, forKey: key)
            }
        }
    }

    static func run() {
        let defaults = UserDefaults.standard
        if !defaults.bool(forKey: "streaming-keys-migrated") {
            let legacyStreamingMappings: [(old: String, new: [String])] = [
                ("parakeet-streaming-enabled", [
                    "streaming-enabled-parakeet-tdt-0.6b-v2",
                    "streaming-enabled-parakeet-tdt-0.6b-v3",
                ]),
            ]

            for mapping in legacyStreamingMappings {
                if let value = defaults.object(forKey: mapping.old) as? Bool {
                    for newKey in mapping.new {
                        defaults.set(value, forKey: newKey)
                    }
                    defaults.removeObject(forKey: mapping.old)
                }
            }

            // Remap CurrentTranscriptionModel if it points to a removed streaming-only model name.
            let removedModelMappings: [String: String] = [
                "stt-rt-v4": "stt-async-v5",
                "voxtral-mini-transcribe-realtime-2602": "voxtral-mini-latest",
            ]

            if let savedModel = defaults.string(forKey: "CurrentTranscriptionModel"),
               let replacement = removedModelMappings[savedModel] {
                defaults.set(replacement, forKey: "CurrentTranscriptionModel")
            }

            // Remap selectedTranscriptionModelName inside each stored ModeConfig.
            // Check both the renamed key and the legacy key so older saved data is fixed
            // before ModeDataMigration copies it forward.
            // Uses JSONSerialization so the migration stays independent of the ModeConfig struct shape.
            remapStoredModeModels(defaults: defaults, mappings: removedModelMappings)

            defaults.set(true, forKey: "streaming-keys-migrated")
        }

        migrateSonioxV5(defaults: defaults)
        migrateSonioxV6(defaults: defaults)
        migrateVoxtral3(defaults: defaults)
    }

    private static func migrateSonioxV5(defaults: UserDefaults) {
        guard !defaults.bool(forKey: "soniox-v5-model-migrated") else { return }

        let mappings = [
            "stt-rt-v4": "stt-async-v5",
            "stt-async-v4": "stt-async-v5",
        ]

        if let savedModel = defaults.string(forKey: "CurrentTranscriptionModel"),
           let replacement = mappings[savedModel] {
            defaults.set(replacement, forKey: "CurrentTranscriptionModel")
        }

        remapStoredModeModels(defaults: defaults, mappings: mappings)
        defaults.set(true, forKey: "soniox-v5-model-migrated")
    }

    private static func remapStoredModeModels(defaults: UserDefaults, mappings: [String: String]) {
        for modeKey in ["modeConfigurationsV2", "powerModeConfigurationsV2"] {
            guard let data = defaults.data(forKey: modeKey),
                  var configs = (try? JSONSerialization.jsonObject(with: data)) as? [[String: Any]]
            else { continue }

            var changed = false
            for index in configs.indices {
                guard let savedModel = configs[index]["selectedTranscriptionModelName"] as? String,
                      let replacement = mappings[savedModel] else { continue }
                configs[index]["selectedTranscriptionModelName"] = replacement
                changed = true
            }
            if changed, let newData = try? JSONSerialization.data(withJSONObject: configs) {
                defaults.set(newData, forKey: modeKey)
            }
        }
    }

    private static func migrateVoxtral3(defaults: UserDefaults) {
        guard !defaults.bool(forKey: "voxtral-3-models-migrated") else { return }
        let legacyModels: Set<String> = [
            "voxtral-mini-latest", "voxtral-mini-2507", "voxtral-mini-2602",
            "voxtral-mini-transcribe-realtime-2602",
        ]

        let globalSelection = defaults.string(forKey: "CurrentTranscriptionModel")
        // The old combined entry used realtime by default. Preserve that behavior.
        if let selected = globalSelection, legacyModels.contains(selected) {
            defaults.set("voxtral-mini-transcribe-realtime-3-0", forKey: "CurrentTranscriptionModel")
        }

        for key in ["modeConfigurationsV2", "powerModeConfigurationsV2"] {
            guard let data = defaults.data(forKey: key),
                  var configs = (try? JSONSerialization.jsonObject(with: data)) as? [[String: Any]] else { continue }
            var changed = false
            for index in configs.indices {
                // Preserve each mode's setting when it inherits the legacy global model.
                let selected = configs[index]["selectedTranscriptionModelName"] as? String
                    ?? configs[index]["selectedWhisperModel"] as? String
                    ?? globalSelection
                guard let selected,
                      legacyModels.contains(selected) else { continue }
                let realtime = configs[index]["isRealtimeTranscriptionEnabled"] as? Bool ?? true
                configs[index]["selectedTranscriptionModelName"] = realtime
                    ? "voxtral-mini-transcribe-realtime-3-0" : "voxtral-mini-transcribe-3-0"
                changed = true
            }
            if changed, let updated = try? JSONSerialization.data(withJSONObject: configs) {
                defaults.set(updated, forKey: key)
            }
        }
        defaults.set(true, forKey: "voxtral-3-models-migrated")
    }
}
