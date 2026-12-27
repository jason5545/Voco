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
}
