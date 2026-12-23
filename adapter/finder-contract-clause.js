/* contract-clause 條款分類模型的「找條款」轉接器（與 contract-review/docs/finder.js 的 keyword-v1 同介面）
   impl = { id, label, version, ready():Promise, predict(texts:string[]):Promise<Array<Object<string,number>>> }
   用法（審約台）：
     <script src="finder.js"></script><script src="finder-contract-clause.js"></script>
     FINDER.use(ContractClauseFinder({ modelRoot: './models/' }));   // 模型檔放在 ./models/contract-clause/
   - 模型與 tokenizer 從 modelRoot 讀（同網站），段落只在這台裝置推論，不會送出。
   - predict 回傳 { 'cuad:<類型>': 分數 }，41 類都有。calibrate=true（預設）時分數已依每類門檻換算：
     分數 >= 0.5 ⇔ 模型機率 >= 該類門檻（門檻在驗證集上挑、存在 labels.json），所以審約台沿用 >= 0.5 判斷即可。
     calibrate=false 時回傳原始 sigmoid 機率。
   - 在 Node 可用 { transformers: await import('@huggingface/transformers') } 傳入函式庫。
   標籤中文名取自 contract-kb 人工整理（CC BY 4.0）；模型訓練資料 CUAD v1 © The Atticus Project（CC BY 4.0）。 */
(function (G) {
'use strict';
const ZH = {
 "cuad:Document Name": "文件名稱",
 "cuad:Parties": "當事人",
 "cuad:Agreement Date": "契約簽訂日",
 "cuad:Effective Date": "生效日",
 "cuad:Expiration Date": "期滿日",
 "cuad:Renewal Term": "續約期間",
 "cuad:Notice Period To Terminate Renewal": "不續約通知期間",
 "cuad:Governing Law": "準據法",
 "cuad:Most Favored Nation": "最惠待遇",
 "cuad:Non-Compete": "競業禁止",
 "cuad:Exclusivity": "獨家",
 "cuad:No-Solicit Of Customers": "不招攬客戶",
 "cuad:Competitive Restriction Exception": "競爭限制之例外",
 "cuad:No-Solicit Of Employees": "不挖角員工",
 "cuad:Non-Disparagement": "不貶損",
 "cuad:Termination For Convenience": "任意終止",
 "cuad:Rofr/Rofo/Rofn": "優先承購／優先要約／優先協商權",
 "cuad:Change Of Control": "控制權變動",
 "cuad:Anti-Assignment": "禁止轉讓",
 "cuad:Revenue/Profit Sharing": "營收／利潤分配",
 "cuad:Price Restrictions": "價格限制",
 "cuad:Minimum Commitment": "最低承諾量",
 "cuad:Volume Restriction": "數量限制",
 "cuad:Ip Ownership Assignment": "智慧財產權歸屬移轉",
 "cuad:Joint Ip Ownership": "智慧財產權共有",
 "cuad:License Grant": "授權範圍",
 "cuad:Non-Transferable License": "不可轉讓授權",
 "cuad:Affiliate License-Licensor": "關係企業授權（授權方）",
 "cuad:Affiliate License-Licensee": "關係企業授權（被授權方）",
 "cuad:Unlimited/All-You-Can-Eat-License": "無限量授權",
 "cuad:Irrevocable Or Perpetual License": "不可撤銷或永久授權",
 "cuad:Source Code Escrow": "原始碼寄存",
 "cuad:Post-Termination Services": "終止後服務",
 "cuad:Audit Rights": "查核權",
 "cuad:Uncapped Liability": "無上限責任",
 "cuad:Cap On Liability": "責任上限",
 "cuad:Liquidated Damages": "違約金",
 "cuad:Warranty Duration": "保證期間",
 "cuad:Insurance": "保險",
 "cuad:Covenant Not To Sue": "不起訴承諾",
 "cuad:Third Party Beneficiary": "第三人利益"
};
function calib(p, t) { return p < t ? 0.5 * p / t : 0.5 + 0.5 * (p - t) / (1 - t); }
function ContractClauseFinder(opt) {
  const o = Object.assign({ modelRoot: './models/', modelName: 'contract-clause', calibrate: true, batch: 8,
    transformersUrl: 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1' }, opt || {});
  let tok = null, model = null, meta = null, loading = null;
  const impl = {
    id: 'onnx:contract-clause', label: '條款分類模型（CUAD＋繁中，瀏覽器本機）', version: '__VERSION__', ZH,
    get labels() { return meta && meta.labels; }, get thresholds() { return meta && meta.thresholds; },
    async ready() {
      if (model) return true;
      loading = loading || (async () => {
        const T = o.transformers || await import(/* webpackIgnore: true */ o.transformersUrl);
        T.env.allowRemoteModels = false; T.env.allowLocalModels = true; T.env.localModelPath = o.modelRoot;
        const base = o.modelRoot.replace(/\/?$/, '/') + o.modelName + '/';
        meta = o.labelsJson || await (await fetch(base + 'labels.json')).json();
        tok = await T.AutoTokenizer.from_pretrained(o.modelName);
        model = await T.AutoModelForSequenceClassification.from_pretrained(o.modelName, { dtype: 'q8' });
      })();
      try { await loading; } catch (e) { loading = null; throw e; }
      return true;
    },
    async predict(texts) {
      await this.ready();
      const out = [], L = meta.labels;
      for (let k = 0; k < texts.length; k += o.batch) {
        const part = texts.slice(k, k + o.batch).map(t => String(t || ' '));
        const { logits } = await model(await tok(part, { padding: true, truncation: true, max_length: 256 }));
        const d = logits.data;
        for (let i = 0; i < part.length; i++) {
          const r = {};
          for (let c = 0; c < L.length; c++) {
            const p = 1 / (1 + Math.exp(-d[i * L.length + c]));
            r['cuad:' + L[c]] = o.calibrate ? calib(p, meta.thresholds[L[c]] ?? 0.5) : p;
          }
          out.push(r);
        }
      }
      return out;
    },
  };
  return impl;
}
ContractClauseFinder.ZH = ZH;
if (typeof module !== 'undefined' && module.exports) module.exports = ContractClauseFinder; else G.ContractClauseFinder = ContractClauseFinder;
})(typeof window !== 'undefined' ? window : globalThis);
