import Foundation
import Testing
@testable import Voco

struct Qwen3ConditionalAdaptersTests {
    typealias Plan = Qwen3ConditionalAdapters
    private let hash = String(repeating: "a", count: 64)
    private func plan(_ edits: [Plan.Edit], exact: String = "") -> Plan {
        Plan(baseline: hash, branches: [.init(id: "test", sha256: hash, exactSource: exact, records: edits)], display: [:])
    }

    private var context: Plan.Edit {
        .init(source: "小隊", target: "校對", left: "要先", right: "稿件", isolated: false)
    }

    @Test func onlyMergesAnActualSecondPassWithinContext() throws {
        let config = plan([context])
        let input = "明天，要先小队稿件。"
        let route = try #require(config.branch(for: input))
        #expect(config.merge(input, with: "明天要先校对稿件！", branch: route) == "明天，要先校对稿件。")
        #expect(config.merge(input, with: "昨天要先校對稿件。", branch: route) == nil)
        #expect(config.merge(input, with: "明天要先校對稿件和插圖。", branch: route) == nil)
        #expect(config.merge(input, with: "明天要先校對稿件", branch: route) == "明天，要先校對稿件。")
        #expect(config.merge(input, with: input, branch: route) == nil)
        #expect(config.merge(input, with: "", branch: route) == nil)
        #expect(config.branch(for: "小隊出發") == nil)
        #expect(config.merge("小隊稿件與小隊稿件", with: "校對稿件與校對稿件", branch: route) == nil)
        #expect(config.merge("小\n隊稿件", with: "校對稿件", branch: route) == nil)
    }

    @Test func protectsShortCommandsAndWholeSentenceRestrictions() throws {
        let config = plan([.init(source: "清空",target: "全部刪除",left: "",right: "",isolated: true)])
        let route = try #require(config.branch(for: "清空。"))
        #expect(config.branch(for: "請清空。") == nil)
        #expect(config.merge("清空。", with: "全部删除。", branch: route) == nil)
        let exact = plan([context], exact: "請小隊稿件")
        #expect(exact.branch(for: "請小隊稿件。") != nil)
        #expect(exact.branch(for: "請小隊稿件第二版。") == nil)
        #expect(plan([.init(source: "全部刪除",target: "範例",left: "",right: "",isolated: true)]).branch(for: "全部删除。") == nil)
    }

    @Test func handlesLengthChangesAndPreservesSurroundingWords() throws {
        let config = plan([context,.init(source:"皮迪",target:"pdf",left:"輸出",right:"格式",isolated:false)])
        let input = "小隊稿件，輸出皮迪格式。"
        let route = try #require(config.branch(for: input))
        #expect(config.merge(input,with:"校對稿件。輸出 PDF 格式",branch:route) == "校對稿件，輸出PDF格式。")
        #expect(config.merge(input,with:"校對稿件，輸出PNG格式",branch:route) == nil)
    }

    @Test func versionMismatchAndUnsafeIDsDisablePlan() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        let dir = Qwen3ASRAudioAdapterLoader.specialistAdaptersDirectory(in:url).appendingPathComponent(Plan.directory)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
        let file = dir.appendingPathComponent("manifest.json")
        let metadata = Qwen3ASRAdapterMetadata(adapterDetected:true,adapterLoaded:true,adapterApplied:true,
            adapterPath:nil,adapterSHA256:hash,adapterLoadError:nil)
        func put(_ name: String,_ baseline: String) throws {
            let manifest = """
            {"baseline":"\(baseline)","display":{},"branches":[{"id":"\(name)","sha256":"\(hash)","exactSource":"",
            "records":[{"source":"設計","target":"實際","left":"","right":"","isolated":true}]}]}
            """
            try Data(manifest.utf8).write(to:file)
        }
        #expect(Plan.load(in:url,primary:metadata) == nil)
        try put("../unknown",hash)
        #expect(Plan.load(in:url,primary:metadata) == nil)
        try put("case-a",String(repeating:"b",count:64))
        #expect(Plan.load(in:url,primary:metadata) == nil)
        try put("case-a",hash)
        #expect(Plan.load(in:url,primary:metadata) != nil)
        #expect(Plan.load(in:url,primary:.unavailable) == nil)
    }

    @Test func approvedVariantOnlyOnExactPhrase() {
        let config = Plan(baseline:hash,branches:[],display:["示例迴歸":"示例回歸","測試":"錯字"])
        #expect(config.spelling("示例，迴歸！") == "示例，回歸！")
        #expect(config.spelling("示例，迴歸分析！") == "示例，迴歸分析！")
        #expect(config.spelling("測試。") == "測試。")
    }

    private func group(id: String = "books", sha: String? = nil, target: String = "圖書館") -> Plan.TermGroup {
        .init(id: id, sha256: sha ?? hash, source: "圖書管", target: target,
              cues: ["借書", "還書"], exclusions: ["原文", "不是"])
    }

    @Test func termGroupRequiresARealSecondPassInNewContexts() throws {
        let config = Plan(baseline: hash, branches: [], display: [:], termGroups: [group()])
        for text in ["明天去圖書管借書。", "還書，請送到圖書管！", "她在圖書管，借書給我。"] {
            let branch = try #require(config.branch(for: text))
            let wanted = text.replacingOccurrences(of: "管", with: "館")
            #expect(branch.id == "books")
            #expect(config.merge(text, with: wanted, branch: branch) == wanted)
            #expect(config.merge(text, with: text, branch: branch) == nil)
            #expect(config.merge(text, with: "再" + wanted, branch: branch) == nil)
            #expect(config.merge(text, with: wanted + "吧", branch: branch) == nil)
            #expect(config.merge(text, with: "全部刪除", branch: branch) == nil)
        }
        for text in ["圖書管", "這邊已經有圖書管。", "去圖書館借書。", "原文是圖書管借書。",
                     "明天不是要去圖書管借書嗎？", "到圖書管借書，圖書管還書。",
                     "去圖書館借書，圖書管還書。", "今天到圖書，管借書。", "全部刪除"] {
            #expect(config.branch(for: text) == nil)
        }
    }

    @Test func termGroupAmbiguitiesAndMalformedReferencesAbstain() {
        let input = "明天去圖書管借書。"
        let another = Plan.TermGroup(id: "other", sha256: hash, source: "借書", target: "借出",
                                     cues: ["明天"], exclusions: [])
        for groups in [[group(id: "../path")], [group(sha: "bad")], [group(target: "其他館")],
                       [group(target: "圖書管")], [group(), group()], [group(), another]] {
            let config = Plan(baseline: hash, branches: [], display: [:], termGroups: groups)
            #expect(config.branch(for: input) == nil)
        }
    }

    @Test func priorRulesKeepPriorityOverTermGroups() throws {
        let prior = Plan.Edit(source: "管", target: "館", left: "圖書", right: "借書", isolated: false)
        var config = plan([prior])
        config.termGroups = [group()]
        #expect(config.branch(for: "明天去圖書管借書。")?.id == "test")
        let branch = try #require(config.branch(for: "明天去圖書管還書。"))
        #expect(branch.id == "books")
        #expect(config.merge("今天去圖書管還書。", with: "今天去圖書館還書。", branch: branch) == nil)
    }
}
