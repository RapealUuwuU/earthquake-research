# 57_hisevent_xcheck.py — IES-R661(摘) PDF vs CWA 1604-1900 CSV 四態對拍
# 只讀、不改任何既有檔；輸出寫到 pipeline/data/historical/
import csv, json, re, sys, io
import pymupdf

PDF = 'pipeline/data/historical/tem_hisevent.pdf'
CSVF = 'pipeline/data/historical/cwa_1604-1900.csv'
OUT_JSON = 'pipeline/data/historical/hisevent_xcheck.json'
OUT_CSV = 'pipeline/data/historical/hisevent_xcheck.csv'

NUM = re.compile(r'^[\d≧.．~-]+$')

def norm_date(s: str) -> str:
    s = s.replace('～', '~').replace(' ', '').replace('　', '')
    s = s.replace('年', '')
    return s.strip('、')

def norm_mag(s: str) -> str:
    s = (s or '').strip().replace('．', '.').replace(' ', '')
    return s

def parse_pdf(path):
    doc = pymupdf.open(path)
    words = []
    for pno in range(doc.page_count):
        for w in doc[pno].get_text('words'):
            x0, y0, x1, y1, text = w[:5]
            words.append((pno, y0, x0, text))
    words.sort(key=lambda t: (t[0], t[1], t[2]))
    # 陰曆 anchor：以朝代/年號開頭才算新紀錄；x<178 的換行續字歸入最近 anchor
    ANCHOR = re.compile(r'^(明|清|萬曆|天啟|崇禎|永曆|康熙|雍正|乾隆|嘉慶|道光|咸豐|同治|光緒|宣統)')
    HEADER_WORDS = {'陰曆', '西元', '北緯', '東經', '徐', '李', '蔡', '備註', '震災地區', '震央地區', '地震規模', '發震時間'}
    words = [w for w in words if w[3].strip() not in HEADER_WORDS]
    anchors = [i for i, (pno, y, x, t) in enumerate(words) if x < 178.0 and ANCHOR.match(t.strip())]
    if not anchors:
        return []
    anchor_set = set(anchors)
    assign = {i: None for i in range(len(words))}
    for i, (pno, y, x, t) in enumerate(words):
        if i in anchor_set:
            continue
        best, best_d = None, 15.0
        for j in anchors:
            apno, ay = words[j][0], words[j][1]
            if apno != pno:
                continue
            d = abs(ay - y)
            if d < best_d:
                best, best_d = j, d
        if best is None:
            prev = [j for j in anchors if (words[j][0], words[j][1]) <= (pno, y)]
            best = prev[-1] if prev else None
        assign[i] = best
    records = [{'anchor_tokens': [words[j][3]], 'tokens': [], 'ay': words[j][1]} for j in anchors]
    rec_of_anchor = {j: records[k] for k, j in enumerate(anchors)}
    for i, a in assign.items():
        if a is None:
            continue
        if words[i][2] < 178.0 and words[i][3].strip() not in HEADER_WORDS:  # 換行續字併入 yinli；表頭字不併
            rec_of_anchor[a]['anchor_tokens'].append((words[i][1], words[i][3]))
        else:
            rec_of_anchor[a]['tokens'].append(words[i][1:])
    for r in records:  # 續字依 y 排序後併入
        cont = [(y, t) for y, t in r['anchor_tokens'][1:]]
        cont.sort(key=lambda p: p[0])
        r['anchor_tokens'] = [r['anchor_tokens'][0]] + [t for _, t in cont]
    out = []
    for rec in records:
        yinli = ''.join(rec['anchor_tokens']).replace(' ', '')
        # skip table header rows that slipped in
        if '陰曆' in yinli or '發震' in yinli:
            continue
        toks = rec['tokens']
        def col(pred):
            sel = [(y, x, t) for y, x, t in toks if pred(x, t)]
            sel.sort(key=lambda t: (t[0], t[1]))
            return sel
        # 西元: x in [160, 234)
        seireki = ''.join(t for _, _, t in col(lambda x, t: 160 <= x < 234))
        seireki = seireki.replace('年', '').replace('～', '~')
        seireki = re.sub(r'(?<=[0-9])(前)$', r' 前', seireki)
        # 震災地區: CJK, x in [225, 303)
        affected = ''.join(t for _, _, t in col(lambda x, t: 225 <= x < 303 and not NUM.match(t)))
        # 震央地區: CJK, x in [303, 400)
        epicenter = ''.join(t for _, _, t in col(lambda x, t: 303 <= x < 400 and not NUM.match(t)))
        # numeric columns
        lat = ''.join(t for _, _, t in col(lambda x, t: 295 <= x < 323 and NUM.match(t)))
        lon = ''.join(t for _, _, t in col(lambda x, t: 323 <= x < 345 and NUM.match(t)))
        xu = ''.join(t for _, _, t in col(lambda x, t: 345 <= x < 363 and NUM.match(t)))
        li = ''.join(t for _, _, t in col(lambda x, t: 363 <= x < 381 and NUM.match(t)))
        cai = ''.join(t for _, _, t in col(lambda x, t: 381 <= x < 400 and NUM.match(t)))
        out.append({'yinli': yinli, 'seireki_raw': seireki, 'seireki': norm_date(seireki),
                    'affected': affected, 'epicenter': epicenter, 'lat': lat, 'lon': lon,
                    'mag_xu': norm_mag(xu), 'mag_li': norm_mag(li), 'mag_cai': norm_mag(cai)})
    return out

def load_csv(path):
    with io.open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        # CSV 把震央地區值併進了北緯欄(數值或地名皆存於北緯)；地名時視為震央地區
        lat_or_epi = (r.get('北緯') or '').strip()
        is_num = bool(re.match(r'^[\d.]+$', lat_or_epi)) if lat_or_epi else False
        out.append({'yinli': (r.get('陰曆') or '').strip(),
                    'seireki_raw': (r.get('西元') or '').strip(),
                    'seireki': norm_date(r.get('西元') or ''),
                    'affected': (r.get('震災地區') or '').strip(),
                    'epicenter': '' if is_num else lat_or_epi,
                    'lat': lat_or_epi if is_num else '',
                    'lon': (r.get('東經') or '').strip(),
                    'mag_xu': norm_mag(r.get('規模_徐')), 'mag_li': norm_mag(r.get('規模_李')), 'mag_cai': norm_mag(r.get('規模_蔡'))})
    return out

def main():
    pdf_rows = parse_pdf(PDF)
    csv_rows = load_csv(CSVF)
    print(f'pdf_records={len(pdf_rows)} csv_records={len(csv_rows)}')
    # pair by 陰曆 exact
    csv_by_yinli = {}
    for i, r in enumerate(csv_rows):
        csv_by_yinli.setdefault(r['yinli'], []).append(i)
    used_csv, pairs, pdf_only = set(), [], []
    for p in pdf_rows:
        cand = csv_by_yinli.get(p['yinli'], [])
        hit = next((i for i in cand if i not in used_csv), None)
        if hit is not None:
            used_csv.add(hit); pairs.append((p, csv_rows[hit]))
        else:
            pdf_only.append(p)
    # try pair pdf_only by seireki exact before declaring unmatched
    csv_by_date = {}
    for i, r in enumerate(csv_rows):
        if i not in used_csv:
            csv_by_date.setdefault(r['seireki'], []).append(i)
    still_pdf_only = []
    for p in pdf_only:
        cand = csv_by_date.get(p['seireki'], [])
        hit = next((i for i in cand if i not in used_csv), None)
        if hit is not None:
            used_csv.add(hit); pairs.append((p, csv_rows[hit]))
        else:
            still_pdf_only.append(p)
    csv_only = [csv_rows[i] for i in range(len(csv_rows)) if i not in used_csv]
    # classify pairs
    stats = {'收錄': 0, '日期不一致': 0, '規模不一致': 0}
    detail = []
    for p, c in pairs:
        date_diff = p['seireki'] != c['seireki']
        mag_diff_fields = [k for k in ('mag_xu', 'mag_li', 'mag_cai') if p[k] != c[k]]
        if date_diff:
            status = '日期不一致'
        elif mag_diff_fields:
            status = '規模不一致'
        else:
            status = '收錄'
        stats[status] += 1
        detail.append({'status': status, 'yinli': p['yinli'],
                       'pdf_date': p['seireki_raw'], 'csv_date': c['seireki_raw'],
                       'mag_xu_pdf': p['mag_xu'], 'mag_xu_csv': c['mag_xu'],
                       'mag_li_pdf': p['mag_li'], 'mag_li_csv': c['mag_li'],
                       'mag_cai_pdf': p['mag_cai'], 'mag_cai_csv': c['mag_cai'],
                       'mag_diff_fields': '|'.join(mag_diff_fields)})
    for p in still_pdf_only:
        detail.append({'status': '未收錄(PDF有/CWA無)', 'yinli': p['yinli'], 'pdf_date': p['seireki_raw'], 'csv_date': '',
                       'mag_xu_pdf': p['mag_xu'], 'mag_xu_csv': '', 'mag_li_pdf': p['mag_li'], 'mag_li_csv': '',
                       'mag_cai_pdf': p['mag_cai'], 'mag_cai_csv': '', 'mag_diff_fields': ''})
    for c in csv_only:
        detail.append({'status': '未收錄(CWA有/PDF無)', 'yinli': c['yinli'], 'pdf_date': '', 'csv_date': c['seireki_raw'],
                       'mag_xu_pdf': '', 'mag_xu_csv': c['mag_xu'], 'mag_li_pdf': '', 'mag_li_csv': c['mag_li'],
                       'mag_cai_pdf': '', 'mag_cai_csv': c['mag_cai'], 'mag_diff_fields': ''})
    counts = {}
    for d in detail:
        counts[d['status']] = counts.get(d['status'], 0) + 1
    with io.open(OUT_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()) if detail else ['status'])
        w.writeheader()
        for d in detail:
            w.writerow(d)
    result = {'pdf_file': PDF, 'pdf_records': len(pdf_rows), 'csv_records': len(csv_rows),
              'paired': len(pairs), 'counts': counts,
              'pdf_only': len(still_pdf_only), 'csv_only': len(csv_only),
              'note': '對拍雙方皆源自 IES-R661(CWA 頁標示底本為鄭葉1989)；PDF 為 TEM 站公開 sample 節錄,非完整目錄。'}
    with io.open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
