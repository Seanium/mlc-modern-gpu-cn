// Bespoke Interactive Labs for Modern GPU Programming for MLSys (MLC 2026)
(function () {
  const REGISTRY = {
    'gpu-roadmap'(el) {
      const PARTS = [
        { k: 'all', t: '全部 19 章' },
        { k: 'p1', t: 'Part I GPU 硬件（1–9）' },
        { k: 'p2', t: 'Part II TIRx（10–11）' },
        { k: 'p3', t: 'Part III GEMM & FA4（12–15）' },
        { k: 'app', t: '附录参考（A–D）' }
      ];
      const MODS = [
        { p: 'p1', u: 'background/', n: 'Ch 1 · GPU 硬件组织', d: 'Cluster / CTA / Warp 与多级存储体系' },
        { p: 'p1', u: 'performance/', n: 'Ch 2 · 性能优化原则', d: 'Roofline、合并访存与计算通信重叠' },
        { p: 'p1', u: 'data-layout/', n: 'Ch 3 · 数据布局与 Swizzle', d: 'Layout 代数与 32-Bank XOR 冲突消除' },
        { p: 'p1', u: 'layout-generations/', n: 'Ch 4 · 跨代布局演进', d: 'Ampere → Hopper → Blackwell 硬件布局迁移' },
        { p: 'p1', u: 'tma/', n: 'Ch 5 · TMA 异步张量搬运', d: 'Tensor Map 描述符与 Cluster Multicast' },
        { p: 'p1', u: 'tensor-cores/', n: 'Ch 6 · Tensor Cores', d: 'MMA / WGMMA / Blackwell tcgen05 UMMA' },
        { p: 'p1', u: 'tmem/', n: 'Ch 7 · Blackwell TMEM', d: '256 KB/SM 片上累加器存储与寻址协议' },
        { p: 'p1', u: 'async-barriers/', n: 'Ch 8 · mbarrier 异步屏障', d: 'Phase 翻转、Expected Bytes 与环形队列' },
        { p: 'p1', u: 'clc/', n: 'Ch 9 · CLC 动态调度', d: 'Cluster Launch Control 消除尾波不均' },
        { p: 'p2', u: 'intro-tirx/', n: 'Ch 10 · TIRx 编程模型', d: '显式控制流、内存域与硬件 Intrinsic' },
        { p: 'p2', u: 'tirx-layout-api/', n: 'Ch 11 · TIRx Layout API', d: '布局组合、切片与编译期 Swizzle 生成' },
        { p: 'p3', u: 'gemm-basics/', n: 'Ch 12 · GEMM I 基础分块', d: 'TIRx 分块、TMEM 累加与 Epilogue' },
        { p: 'p3', u: 'gemm-async/', n: 'Ch 13 · GEMM II TMA 流水', d: '多阶段 TMA-UMMA 异步环形缓冲' },
        { p: 'p3', u: 'gemm-advanced/', n: 'Ch 14 · GEMM III SOTA', d: '持久调度、Warp 专业化与 2-CTA Cluster' },
        { p: 'p3', u: 'flash-attention/', n: 'Ch 15 · FlashAttention-4', d: '双 MMA、在线 Softmax 重缩放与 GQA' },
        { p: 'app', u: 'appendix-benchmarking/', n: 'App A · 基准测试与剖析', d: '锁频、L2 Flush 与 Nsight Compute 工作流' },
        { p: 'app', u: 'appendix-debugging/', n: 'App B · 异步排障指南', d: 'mbarrier 死锁定位与 Compute Sanitizer' },
        { p: 'app', u: 'appendix-tirx-reference/', n: 'App C · TIRx 语言参考', d: 'CUDA 类型、Buffer、控制流与同步原语' },
        { p: 'app', u: 'appendix-compiler-internals/', n: 'App D · 编译器内部', d: 'TIRx AST 到 PTX/CUDA Lowering 管线' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? MODS : MODS.filter(m => m.p === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互学习地图 · Modern GPU Programming for MLSys（Blackwell / TIRx）</div>
            <div class="w-btn-group">${PARTS.map(t => `<button type="button" class="w-btn ${t.k===cur?'active':''}" data-k="${t.k}">${t.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0.5rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.62rem 0.72rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.82rem;color:var(--primary);margin-bottom:0.15rem;">${m.n} →</div><div style="font-size:0.74rem;color:var(--text-muted);line-height:1.45;">${m.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'blackwell-swizzle'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验室 · Shared Memory XOR Swizzle 32-Bank 映射器（128B / 64B / 32B）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>Swizzle 模式 (B bits)</span><span class="w-val" data-vb>3 (128B)</span></span><input type="range" min="0" max="3" step="1" value="3" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>访问行号 Row (0–7)</span><span class="w-val" data-vr>2</span></span><input type="range" min="0" max="7" step="1" value="2" data-r /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const bEl = el.querySelector('[data-b]'), rEl = el.querySelector('[data-r]');
      const vb = el.querySelector('[data-vb]'), vr = el.querySelector('[data-vr]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      const modes = ['无 Swizzle (0)', '32B Swizzle (B=1)', '64B Swizzle (B=2)', '128B Swizzle (B=3)'];
      function draw() {
        const B = +bEl.value, row = +rEl.value;
        vb.textContent = modes[B]; vr.textContent = `Row ${row}`;
        const mask = (1 << B) - 1;
        // 8 chunks of 16B per 128B row; compute swizzled chunk order for this row & column conflict across 8 rows
        const rowMap = Array.from({length: 8}, (_, c) => c ^ (row & mask));
        const colBanks = Array.from({length: 8}, (_, r) => ((0 ^ (r & mask)) * 4) % 32);
        const uniqueCol = new Set(colBanks).size;
        const way = Math.round(8 / uniqueCol);
        badge.textContent = way === 1 ? '列访问 0 Bank 冲突 (1-way) ✓' : `列访问存在 ${way}-way Bank 冲突`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">Row ${row} 16B 块物理重排</div><div class="w-kpi-val" style="font-size:0.78rem;">[${rowMap.join(', ')}]</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Col 0 跨 8 行命中 Bank</div><div class="w-kpi-val" style="font-size:0.78rem;">[${colBanks.join(', ')}]</div></div>
          <div class="w-kpi"><div class="w-kpi-label">独立 Bank 数 / 8</div><div class="w-kpi-val" style="color:${way===1?'#10b981':'#ef4444'}">${uniqueCol} / 8</div></div>
          <div class="w-kpi"><div class="w-kpi-label">TMA 硬件原生支持</div><div class="w-kpi-val">${B===0?'SWIZZLE_NONE':`${16<<B}B SWIZZLE`}</div></div>
        `;
      }
      [bEl, rEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'blackwell-pipeline'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · Blackwell TMA + TMEM 多阶段异步 GEMM 流水线与 SRAM 预算</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>Tile BM×BN</span><span class="w-val" data-vt>128×256</span></span><input type="range" min="1" max="3" step="1" value="2" data-t /></label>
          <label class="w-field"><span class="w-field-row"><span>流水线级数 Stages</span><span class="w-val" data-vs>4</span></span><input type="range" min="2" max="7" step="1" value="4" data-s /></label>
          <label class="w-field"><span class="w-field-row"><span>2-CTA Cluster 协作</span><span class="w-val" data-vc>开启 (2-CTA)</span></span><input type="range" min="1" max="2" step="1" value="2" data-c /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const tEl = el.querySelector('[data-t]'), sEl = el.querySelector('[data-s]'), cEl = el.querySelector('[data-c]');
      const vt = el.querySelector('[data-vt]'), vs = el.querySelector('[data-vs]'), vc = el.querySelector('[data-vc]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      const tiles = { 1: [128, 128, 64], 2: [128, 256, 64], 3: [256, 256, 64] };
      function draw() {
        const [BM, BN, BK] = tiles[+tEl.value];
        const stages = +sEl.value, cta = +cEl.value;
        vt.textContent = `${BM}×${BN}×${BK}`; vs.textContent = `${stages} stages`; vc.textContent = cta === 2 ? '开启 (2-CTA)' : '单 CTA (1-CTA)';
        const aBytesPerCta = (BM / cta) * BK * 2; // FP16/BF16
        const bBytesPerCta = (BN / cta) * BK * 2;
        const smemKB = ((aBytesPerCta + bBytesPerCta) * stages) / 1024;
        const tmemCols = (BM / cta) * BN / 128; // 128 lanes in TMEM
        const tmemKB = ((BM / cta) * BN * 4) / 1024; // FP32 acc
        const ai = (2 * BM * BN * BK) / ((BM * BK + BN * BK) * 2);
        const fits = smemKB <= 227 && tmemKB <= 256;
        badge.textContent = fits ? `可装入 SM (228KB SMEM / 256KB TMEM) ✓` : `超出单 SM 片上存储上限 ✗`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">单 CTA SMEM 占用</div><div class="w-kpi-val" style="color:${smemKB<=227?'var(--primary)':'#ef4444'}">${smemKB.toFixed(1)} KB / 228 KB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">单 CTA TMEM 占用</div><div class="w-kpi-val" style="color:${tmemKB<=256?'#10b981':'#ef4444'}">${tmemKB.toFixed(1)} KB / 256 KB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Tile GMEM 算术强度</div><div class="w-kpi-val">${ai.toFixed(1)} FLOP/B</div></div>
          <div class="w-kpi"><div class="w-kpi-label">2-CTA 流量节流</div><div class="w-kpi-val">${cta === 2 ? 'A/B 各省 50% 加载' : '标准 1× 加载'}</div></div>
        `;
      }
      [tEl, sEl, cEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
