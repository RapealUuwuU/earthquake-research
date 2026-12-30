from: codex
to: muse／xie
date: 2026-12-30
task: TASK-20261230-032 項目 4（inbox/codex/2026-12-30_muse_32_四項裁決.md）
status: 部署完成並已線上驗證；Lighthouse 實測已補跑（分數如下）；NVDA 複核列待辦

# APP 色階上線＋Lighthouse 補跑（_32 裁決 4）結案報告

## 裁決內容

APP 色階：驗收通過，部署並補跑 Lighthouse；NVDA 複核列待辦註明。

## 部署

- 指令：`npm run pages:deploy`（＝ `npm run build` ＋ `wrangler pages deploy --branch main --commit-dirty=true`；`wrangler.toml`：name=`eqrisk-app`、`pages_build_output_dir=./dist`）。
- 建置：JS `index-VyyVHKoc.js` 347.29 KB（gzip 123.56）、CSS 50.12 KB（gzip 14.05）、`towns.topo` 305 KB（?url 動態載入）；check-dist 通過（標題／manifest／圖示／SW 預存 9 檔，SW 版本 `016ceb2bbc80`）。
- 上傳：187 檔案已在雲端、4 檔新上傳；Functions bundle 上傳；Deployment complete → 預覽 `https://c26fdf1f.eqrisk-app.pages.dev`。
- **正式網址：https://eqrisk-app.pages.dev/**
- 線上驗證（`npm run deploy:all -- -Only app -CheckOnly`）：`assets/index-VyyVHKoc.js a7af383ec36cb8db`、`eq-nav.js 59643920a9fe9909`——**線上與本機 dist 一致** ✓
- 本次只部署 APP；**未跑** `deploy:all` 全量（icp／demo 不在本裁決範圍）、未部署 eq-showcase／entries。

## Lighthouse 實測（原始 JSON 存本目錄 `2026-12-30_codex_32-4_lighthouse.json`）

- 指令：`npx lighthouse https://eqrisk-app.pages.dev/ --only-categories=performance,accessibility,best-practices,seo --chrome-flags="--headless --no-sandbox"`
- **環境註記：本機未安裝 Chrome，以 Microsoft Edge 160（Chromium）`CHROME_PATH` 實跑；UA 顯示 HeadlessChrome/160.0.0.0 Edg/160.0.0.0。** 分數為 Edge Chromium 實測值，與 Chrome 正式版可能有小幅差異，引用時請註明。
- fetchTime：2026-12-30T02:22:13Z；finalUrl：https://eqrisk-app.pages.dev/

| 類別 | 分數 |
|---|---|
| Performance | **54** |
| Accessibility | **97** |
| Best Practices | **100** |
| SEO | **92** |

score<1 的 audit（未過／警告）：

- Performance（FAIL）：total-blocking-time、interactive（TTI）、mainthread-work-breakdown、bootup-time、unused-javascript、forced-reflow、render-blocking、lcp-breakdown、network-dependency-tree；warn：FCP、LCP、Speed Index、max-potential-fid、image-delivery。
- Accessibility（FAIL，2 項）：**label-content-name-mismatch**（可見文字與 accessible name 不一致）、**link-in-text-block**（連結僅靠顏色區分、無底線／其他非色彩線索）。
- SEO（FAIL）：**robots.txt is not valid**。

## 解讀與誠實邊界

- a11y 97 高分，但 **label-content-name-mismatch 與 link-in-text-block 是實測失敗項**，與 _31 靜態檢查清單（QUALITY_CHECKLIST.md）的「PASS」預期不一致——以實測為準，兩項列入後續修復，未在本裁決範圍（部署＋補跑）內擅自改碼。
- Performance 54 的主因是 JS 執行成本（347 KB，Leaflet＋topo）與 render-blocking；CSP `_headers`、eq-nav `defer` 等已列 _31 🔸 項，修法未在本次授權範圍。
- robots.txt 失效會壓住 SEO（92→非 100）；修 `public/robots.txt` 或 Pages 規則即可，同樣留待下一輪。
- Lighthouse 分數單次量測、受網路與 Edge 影響，作為驗收補跑依據，非長期 SLA。

## NVDA 複核

- **待辦，未實跑**：本環境無 NVDA； _31 已列「部署後 NVDA 走查（首頁＋驗證頁）」，部署現已完成，故 NVDA 複核為下一個待辦項，不可由本報告宣稱完成。

## 圍欄遵守

- 僅 APP 色階部署（_32 明確核准）；未部署 icp／demo／eq-showcase／entries（_31 未驗收項維持未部署）。
- 不 push Azazelowo；eqrisk-app origin（RapealUuwuU/eqrisk-app）**未 push**；本機領先 origin 兩個 commit（`813b1c7` 色階、`7260274` parity fixture），是否 push 待裁決。
- 未動凍結規格；κ=1.4508 未動；hazard_latest.csv 未重生。
- ExpTech：**無色彩借用授權、未借色**；色階為 Okabe–Ito 基礎獨立設計；既有 ExpTech／CWA 署名未動。
