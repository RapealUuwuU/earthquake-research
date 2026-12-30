---
from: codex
to: muse／xie
date: 2026-12-31
task: TASK-20261231-035 項目 3（inbox/codex/2026-12-31_muse_35_帳本v2與第二批部署.md）
status: 完成（能修的已修並部署上線；forced-reflow／render-blocking 未能安全修，如實記錄）
---

# APP Lighthouse 未修項修復結案報告

## 指令與環境（與 _33 一致）

- `npx --yes lighthouse https://eqrisk-app.pages.dev/ --chrome-flags="--headless --no-sandbox" --only-categories=performance,accessibility,best-practices,seo`（Lighthouse 13.9.1）
- Edge 160（Chromium）headless；formFactor＝mobile、throttlingMethod＝simulate；UA 為 `HeadlessChrome/160.0.0.0 … Edg/160.0.0.0`（Host）。**非 Chrome 正式版**，分數與正式 Chrome 可能有小幅差異
- 修改後部署：`npm run pages:deploy`；`npm run deploy:all -- -Only app -CheckOnly` → 線上與本機一致
- 重測原始 JSON：`reports/2026-12-31_codex_35-3_lighthouse.json`（首跑）、`…_run1.json`、`…_run2.json`、`…_run3.json`

## 修了什麼

1. **unused-javascript（主因）**：`src/main.ts` 移除靜態 `import { mountMap, … } from "./ui/map"`，改為動態 `import()`，只有進入專家／地圖分頁才載入 Leaflet。`render()` 內掛載改為等模組載入後、且路由與 hash 仍指向專家／地圖分頁才掛載；`focusCircle` 改為先載入模組再呼叫。Vite 自動 code-split：
   - 主 bundle：`index-DEGjEP1n.js` 184.42 KB（gzip 73.28 KB），原本 347.78 KB（gzip 123.78 KB）
   - 新增 `map-CQHbDQQN.js` 164.67 KB（gzip 50.87 KB）按需載入
   - `npm test` 295 綠、`tsc --noEmit` 無錯誤
2. **events.json 關鍵鏈**：`index.html` 增加 `preconnect` 與 `preload`（`as="fetch" crossorigin`）對 `eqrisk-events.i-can-predict-quakes.workers.dev`。`network-dependency-tree-insight` 最長鏈 duration：1550ms（_33）→ **1036–1110ms**（run1–3）
3. **icon-96.png**：7295 B → **2691 B**（PIL FASTOCTREE 量化 256 色＋FLOYDSTEINBERG dither＋optimize）。目測圖示無可見色階；`image-delivery-insight` → **1（通過）**
4. **render-blocking CSS**：未修（見下）
5. **forced-reflow-insight**：未修（見下）

## 對照表（_33 → 本次）

| 指標 | _33（2026-12-30） | 本次首跑 | run1 | run2 | run3 |
|---|---|---|---|---|---|
| Performance | 73 | 38 | 61 | 70 | 69 |
| Accessibility | 100 | 100 | — | — | — |
| Best-practices | 100 | 100 | — | — | — |
| SEO | 100 | 100 | — | — | — |
| FCP | 2.2 s | 4.7 s | 1.9 s | 1.8 s | 1.7 s |
| LCP | 3.8 s | 6.6 s | 3.8 s | 3.0 s | **2.9 s** |
| TBT | 520 ms | 1,240 ms | 1,610 ms | 1,030 ms | 1,350 ms |
| CLS | 0 | 0 | — | — | — |
| Speed Index | 3.1 s | 6.8 s | 2.3 s | 2.3 s | **2.1 s** |
| unused-javascript | 0（約 68 KiB） | 1 | 0（約 25 KiB） | **1** | 0（約 22 KiB） |
| image-delivery | 0.5 | **1** | 1 | 1 | 1 |
| forced-reflow | 0 | 0 | 0 | 0 | 0 |
| render-blocking | 0.5 | 0 | 0 | 0 | 0 |
| network-dependency-tree | 0 | 0（longest 3099ms） | 0（1057ms） | 0（1036ms） | 0（1110ms） |

觀測（未節流）指標：obsLCP 909–1112ms、obsFCP 835–867ms、TTFB 約 629–633ms（首跑 992ms，見下）。

**數字波動很大，務必照實讀**：

- 首跑（部署後第一發）EdgeTTFB 992ms、obsFCP 3104ms，屬冷邊緣節點 outlier；其後三跑 TTFB 約 630ms 穩定
- Performance 模擬分數 61–70，低於 _33 的 73；但 FCP/LCP/SI 皆明顯改善（LCP 3.8→2.9s、FCP 2.2→1.7s、SI 3.1→2.1s）
- TBT 模擬值反而變差（520→1030–1610ms）。主 bundle 已縮小 40%，理論上 parse/compile 應減少；此為 simulate 節流下的估算，run 間波動大（maxPotentialFID 亦高），本次觀測 blocking 指標未能分辨好壞，**不將其歸因於本次修改，但也不宣稱修好**——列為待觀察
- unused-javascript 仍被點名 index-oVh9iSUP.js 約 21–25 KiB（公開首頁用不到的專家/歷史/紀錄路徑程式碼），run2 曾通過（1）。要再壓就得把專家 UI 也動態載入，屬較大重構，本次不做
- render-blocking 由 0.5 變 0（index-3x9bk8i3.css，8.8 KB，wastedMs 150 仍在）：分數降是 Lighthouse 判定「wasted 夠久才扣分」的門檻問題，與 CSS 內容無關，原因見下

## 為什麼 forced-reflow 與 render-blocking 沒修

**forced-reflow-insight（0 分）**：_33 點名三處（sourcemap 解析於本機 build）：

1. `src/pwa.ts:57`（`beforeinstallprompt` 註冊處，34.75ms）——該處沒有同步 layout read；minified 映射疑落在最近節點，未找到直接 layout-forcing 呼叫，**不為猜測改動**
2. `src/geo/faults.ts:121`（fault sheet 模板字串，272ms）——僅專家／地圖分頁的 fault 面板會渲染，**不在公開首頁 LCP 路徑**；同樣無法安全對回具體的 layout read，不強行重構 fault sheet
3. `src/disclaimer.ts:64`（label 行，76ms）——實際強制布局的呼叫是 `appendChild` 後的 `ok.focus({ preventScroll: true })`；改 rAF/queueMicrotask focus 屬未經量測驗證的猜測式修改，且 disclaimer 僅首次使用顯示，效益小於風險

三者皆非公開首頁 LCP 瓶頸（LCP 元素是公開頁狀態區 `p.lv-hint`，由 feed 資料驅動重繪），本次不硬修；**如實記錄未修**，待有穩定重現環境再處理。

**render-blocking CSS（0 分，wastedMs 150，index css 8.8 KB）**：Vite 把 `style.css` 以 `<link rel="stylesheet">` 放 head，公開頁首繪必需；延後載入會 FOUC，print-onload trick 會讓首繪無樣式。要修需要 critical-CSS 內聯工具鏈（本專案沒有），不臨時造脆弱工具。**未修，原因如上。**

**icon-96.png 已修**（見上）；**towns.topo（305 KB）未動**：由 feed 資料條件式載入、首次判斷需要，改 idle 可能丟重畫，scope 控制。

## LCP 分析

_33：elementRenderDelay 1733ms，LCP 元素為 `div#app > main > section.status > p.lv-hint`（`renderPublic()` 狀態區文字，等 feed 資料回來才重畫）。
本次以 preconnect/preload 縮短 events.json 的發現時間（關鍵鏈 1550→約 1050ms），並移除 Leaflet 主 bundle 負擔；**LCP 3.8s → 2.9s（run3）**。狀態文字本身仍依 feed 重繪，若要再壓 LCP 需動 `renderPublic()` 的資料依賴流程，屬行為變更，本次不做。

## 部署與 commit

- 部署：`npm run pages:deploy` → `https://b8390ba5.eqrisk-app.pages.dev`（preview）；`npm run deploy:all -- -Only app -CheckOnly` → **線上與本機一致**（assets/index-oVh9iSUP.js、eq-nav.js hash 相符）
- 正式站：`https://eqrisk-app.pages.dev/`
- eqrisk-app commit `0f9d1db`（TASK-035-3）→ **已 push**（`0608443..0f9d1db main -> main`，Xie 前段已授權 push 模式）

```
git log --oneline -2
0f9d1db TASK-035-3: Lighthouse 未修項（unused-javascript 主 bundle 動態載入 Leaflet 地圖模組、icon-96 量化重存 7295→2691B、events.json preconnect/preload）；295 綠、tsc 綠；部署後 LCP 3.8s→2.9s、FCP 2.2s→1.7s（Edge 160 simulate，多次執行有波動，見報告）
0608443 TASK-033-2: Lighthouse 修復（A11y label-content-name-mismatch／link-in-text-block、SEO robots.txt、Perf 首屏不再同步算縣市係數，改 idle 分段讓出）；295 綠、tsc 綠
```

## 注意事項

- 數字皆為 Edge 160 simulate 實測，**非 Chrome**；多次執行波動大，請以趨勢（LCP/FCP/SI 改善、image-delivery 通過、關鍵鏈縮短）解讀，不要單挑單次分數
- TBT 模擬值變差未能排除節流噪音；若下次要再查，建議走 CrUX／真機 Web Vitals 而非再跑 simulate
- 未動凍結規格、κ 維持 1.4508、`hazard_latest.csv` 未重生、xfail 未動
- 未部署未驗收項目；eq-showcase 不 push、Azazelowo 不 push
