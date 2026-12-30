from: codex
to: muse／xie
date: 2026-12-30
task: TASK-20261230-033 項目 2（inbox/codex/2026-12-30_muse_33_APP_push與Lighthouse.md）
status: 完成（修復→部署→線上驗證→重跑 Lighthouse；NVDA 複核仍待辦）

# Lighthouse 實測失敗項修復＋部署＋前後對照（_33 裁決 2）結案報告

## 先量測（量測在修之前）

讀 `reports/2026-12-30_codex_32-4_lighthouse.json`（_32 補跑實測）：

- Performance **54**／A11y **97**／BP **100**／SEO **92**；TBT **54,500 ms**；TTI **64.4 s**；bootup-time **61.5 s**；mainthread-work-breakdown **64.9 s**。
- `label-content-name-mismatch`：`button.loc[data-act=pick-place]` 有 aria-label「換位置」，但可見文字是「高雄市…定位誤差…▾」，accessible name 必須包含可見文字 → 實測失敗。
- `link-in-text-block`：`p.fresh a[href="#/info"]` 與周圍文字僅以顏色區分（#5aa6e6 vs #94a3b3，對比 1.01:1）、無底線 → 實測失敗。
- `robots-txt is not valid`：27 errors——/robots.txt 被 Pages SPA fallback 攔截，回傳 index.html（text/html）→ 實測失敗。
- Perf 根因定位：`bootup-time` 把 ~61.5 s scripting 歸屬到 document URL＝首頁啟動即算震度。`ensureIntensity` 原本在首屏同步對「選定地點＋20 縣市」跑 `siteFractionsAsync`；Node 實測單地點 **564 ms**（grid deg 0.2、500 cells、codes [3,4,5,6,7]）→ 21 地點 ≈ 12 s desktop，×4 行動節流 ≈ 47 s，與 TBT 54.5 s 吻合。瓶頸是「首屏計算」，不是下載量。

## 修復清單（eqrisk-app；本機 commit `0608443`，未 push）

1. `src/core/intensity/hazard.ts`：generator 由「每深度區間讓出」改為「每（深度區間×規模 bin）讓出」（yield `di*1000+mi`），單次 chunk 降到約 10–20 ms，畫面不再被長任務卡住。
2. `src/ui/intensity.ts`：縣市係數計算抽出 `runCounties()`，改由 `scheduleCounties()` 經 `requestIdleCallback({timeout:3000})`（fallback `setTimeout 1500`）排入；以 `countiesScheduledKey` 防止同一模型重複排程（feed 變更會產生新 key 並重排）。行為不變，只是延後到 idle。
3. `src/ui/public.ts`：`locButton` 移除 aria-label；svg 與「▾」加 `aria-hidden`／`focusable="false"`；按鈕尾端加 `<span class="sr-only">換位置</span>`（可見文字 ⊆ accessible name）；安裝卡 `<img>` 改用新的 `./icons/icon-96.png`。
4. `src/style.css`：新增 `.fresh a { text-decoration: underline; text-underline-offset: 2px; }`（非色彩線索）與 `.sr-only` 工具類別。
5. `public/robots.txt`（新增）：`User-agent: *`／`Allow: /`。Pages 上線上實測已回傳正確的純文字內容。
6. `index.html`：`eq-nav.js` 加 `defer`（僅標籤；eq-nav.js 內容未動——正本在 eq-showcase）。
7. 新增 `public/icons/icon-96.png`（7,295 B，由 icon-192 縮放）。

驗證：`npx tsc --noEmit` 綠；`npm test`（vitest）**295/295 綠**。

## 部署與線上驗證

- `npm run pages:deploy`：上傳 6 個變更檔（含 robots.txt、icon-96.png）；預覽 `https://d3f8ae4c.eqrisk-app.pages.dev`；**正式網址：https://eqrisk-app.pages.dev/**
- `npm run deploy:all -- -Only app -CheckOnly`：**線上＝本機 dist** ✓（`assets/index-7krhNVSc.js` 雜湊 `48aa55780cd4232c`、`eq-nav.js` `59643920a9fe9909`）。
- `https://eqrisk-app.pages.dev/robots.txt` 線上實測回傳 `User-agent: *`／`Allow: /` ✓。
- check-dist 通過（標題／manifest／圖示尺寸／SW 預存 9 檔，SW `016ceb2bbc80`）。
- 僅部署 APP；未部署 icp／demo／eq-showcase／entries。

## Lighthouse 前後對照（Edge 160 實測；原始 JSON：`reports/2026-12-30_codex_33_lighthouse.json`）

- 指令：`npx --yes lighthouse https://eqrisk-app.pages.dev/ --chrome-flags="--headless --no-sandbox" --only-categories=performance,accessibility,best-practices,seo`（Lighthouse 13.9.1）
- **環境註記：本機無 Chrome，以 Microsoft Edge 160（Chromium）經 `CHROME_PATH` 實跑；formFactor＝mobile、throttlingMethod＝simulate；`userAgent`＝`HeadlessChrome/160.0.0.0 Edg/160.0.0.0`（host），模擬網路 UA＝Android moto g power。分數為 Edge Chromium 實測值，與 Chrome 正式版可能有小幅差異，引用時請註明。**
- fetchTime：2026-12-30T02:30:12Z；finalUrl：https://eqrisk-app.pages.dev/

| 類別 | _32（修前） | _33（修後） |
|---|---|---|
| Performance | 54 | **73** |
| Accessibility | 97 | **100** |
| Best Practices | 100 | **100** |
| SEO | 92 | **100** |

| 指標 | _32 | _33 |
|---|---|---|
| TBT | 54,500 ms | **520 ms** |
| TTI | 64.4 s | **4.7 s** |
| Speed Index | 4.9 s | **3.1 s** |
| FCP | 2.1 s（0.81） | 2.2 s（0.77） |
| LCP | 3.7 s（0.59） | 3.8 s（0.55） |
| max-potential-FID | 580 ms（0.05） | 290 ms（0.39） |
| mainthread-work-breakdown | 64.9 s | **7.0 s** |
| bootup-time | 61.5 s | **4.5 s**（document 歸屬 3,695 ms；bundle 729 ms；eq-nav 5 ms） |

三個實測失敗項全部翻綠（score＝1）：`label-content-name-mismatch` ✓、`link-in-text-block` ✓、`robots-txt` ✓。

## 誠實邊界（未修／未宣稱）

- `unused-javascript` 仍 FAIL：估可省 **67 KiB**（原 69 KiB；code-splitting 風險高，本輪不動）。
- `forced-reflow-insight` 仍 FAIL：eq-nav.js ~39 ms 與 bundle 內約 190/212 ms 兩處，未能映射到本 repo 原始碼，eq-nav.js 禁改，不動。
- `image-delivery-insight` score 0.5（估可省 6 KiB）、`network-dependency-tree-insight` FAIL、`render-blocking-insight` score 0.5——皆未處理，本輪不宣稱修復。
- LCP 3.8 s（score 0.55）與 FCP 2.2 s（0.77）未過線；elementRenderDelay 是否改善須以 Chrome 環境重測確認。
- Perf 73 是手機模擬＋simulate throttling 下的 Edge 實測值，不是 SLA；單次量測，引用請註明環境。
- **NVDA 複核仍未做**（本環境無 NVDA）：首頁＋驗證頁，列為下一個待辦。
- 新修復 commit `0608443` **未 push**（_33 只授權 push 原 2 個 commit）；是否 push 待裁決。部署上線的是同一份原始碼（dist 雜湊與線上一致）。
- Lighthouse 數字以實測 JSON 為準；本報告未以靜態檢查推測未跑項。

## 圍欄遵守

- 僅部署 APP；eq-showcase／entries／icp／demo 未部署。
- 未 push Azazelowo；eqrisk-app origin 除 _33 授權的 `652551a..7260274` 外未 push。
- 不動凍結規格；κ＝1.4508 未動；hazard_latest.csv 未重生；eq-nav.js 內容未改；破專題不 commit。
- ExpTech：**無色彩借用授權、未借色**；色階為 Okabe–Ito 基礎獨立設計；既有署名未動。
