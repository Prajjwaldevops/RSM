/* ============================================================
   REE Extraction Predictor — Application Logic
   ============================================================ */

// ──────────────────────────────────────────
//  Constants
// ──────────────────────────────────────────
const REACTOR = {
    capacity: 250,       // mL
    workingVol: 200,     // mL = 0.2 L
    sampleMass: 5,       // g
    SL_ratio: 0.025,     // g/mL
    F: 40,               // mL/g
    reeContent: 280,     // ppm
    molarMass: {
        NH4Cl: 53.49,
        MgCl2: 95.21,
        Na2CO3: 105.99
    }
};

const FACTOR_RANGES = {
    nh4cl:  { min: 0.1, max: 2.0, center: 1.05 },
    mgcl2:  { min: 0.5, max: 2.0, center: 1.25 },
    na2co3: { min: 0.5, max: 2.0, center: 1.25 },
    temp:   { min: 150, max: 200, center: 175 },
    time:   { min: 60,  max: 500, center: 280 }
};

const FACTOR_NAMES = {
    nh4cl: 'NH₄Cl (M)',
    mgcl2: 'MgCl₂ (M)',
    na2co3: 'Na₂CO₃ (M)',
    temp: 'T (°C)',
    time: 't (min)'
};

// ──────────────────────────────────────────
//  Physics Model
// ──────────────────────────────────────────
function estimateREE(nh4cl, mgcl2, na2co3, temp, time, slRatio) {
    const R = 8.314;
    const Ea = 45000;
    const T_K = temp + 273.15;
    const T_ref = 423.15;
    const arrhenius = Math.exp(-Ea / R * (1 / T_K - 1 / T_ref));
    const f_temp = Math.min(Math.max(arrhenius, 0.5), 4.0);
    const k_eff = 0.006 * f_temp;
    let f_time = 1.0 - Math.exp(-k_eff * time);
    f_time = Math.min(Math.max(f_time, 0.1), 0.98);
    const f_nh4cl = 0.25 + 0.55 * (nh4cl / (nh4cl + 0.6));
    const f_mgcl2 = 0.20 + 0.40 * (mgcl2 / (mgcl2 + 0.8));
    const f_na2co3 = 0.30 + 0.70 * na2co3 * Math.exp(-0.35 * na2co3);
    const f_sl = 0.60 + 0.40 * (slRatio / (slRatio + 15.0));
    const reagent = 0.40 * f_nh4cl + 0.20 * f_mgcl2 + 0.25 * f_na2co3 + 0.15 * f_sl;
    let base = f_temp * f_time * reagent;
    const int1 = 0.04 * (nh4cl / 2.0) * ((temp - 150) / 50);
    const int2 = -0.025 * (na2co3 / 2.0) * ((temp - 150) / 50);
    const int3 = -0.015 * (nh4cl / 2.0) * (mgcl2 / 2.0);
    const int4 = 0.02 * (na2co3 / 2.0) * ((time - 60) / 440);
    const int5 = 0.03 * ((slRatio - 20) / 20) * ((temp - 150) / 50);
    const int6 = -0.01 * (nh4cl / 2.0) * (na2co3 / 2.0);
    let ree_pct = (base + int1 + int2 + int3 + int4 + int5 + int6) * 100;
    ree_pct = Math.min(Math.max(ree_pct, 5), 88);
    const vol_mL = slRatio * 5.0;
    const sampleMass = vol_mL / slRatio;
    const ree_mg = (ree_pct / 100) * 0.28 * sampleMass;
    const R2 = ree_mg / (vol_mL / 1000);
    const downstream = 0.88 + 0.08 * (temp - 150) / 50;
    const R3 = Math.min(Math.max(ree_pct * downstream, 3), 85);
    return { ree_pct, R2, R3 };
}

// RSM Design Matrix (38 runs from RSM_Leaching_Updated)
const RSM_DESIGN = [
    {run:1, nh4cl:2, mgcl2:2, na2co3:2, temp:200, time:500, sl:40},
    {run:2, nh4cl:1.46, mgcl2:1.7, na2co3:1.1675, temp:150, time:500, sl:27.8},
    {run:3, nh4cl:0.8, mgcl2:1.67, na2co3:0.8825, temp:187, time:489, sl:40},
    {run:4, nh4cl:2, mgcl2:2, na2co3:2, temp:153.75, time:390, sl:40},
    {run:5, nh4cl:0.8, mgcl2:0.5, na2co3:2, temp:200, time:60, sl:20},
    {run:6, nh4cl:0.5, mgcl2:0.5, na2co3:2, temp:150.534, time:489, sl:35.4},
    {run:7, nh4cl:0.5, mgcl2:2, na2co3:0.5, temp:200, time:500, sl:20},
    {run:8, nh4cl:0.5, mgcl2:2, na2co3:2, temp:150, time:436.2, sl:40},
    {run:9, nh4cl:1.7525, mgcl2:0.5, na2co3:1.55, temp:175, time:449.4, sl:38.7},
    {run:10, nh4cl:1.4525, mgcl2:0.5, na2co3:1.07, temp:150, time:163.4, sl:27.5},
    {run:11, nh4cl:2, mgcl2:1.22781, na2co3:1.925, temp:172.5, time:81.2927, sl:30.5702},
    {run:12, nh4cl:1.7525, mgcl2:0.5, na2co3:1.55, temp:175, time:449.4, sl:38.7},
    {run:13, nh4cl:0.5, mgcl2:2, na2co3:0.5, temp:154.25, time:229.4, sl:32.3},
    {run:14, nh4cl:2, mgcl2:1.22, na2co3:0.5, temp:150, time:317.4, sl:40},
    {run:15, nh4cl:2, mgcl2:1.22781, na2co3:1.925, temp:172.5, time:81.2927, sl:30.5702},
    {run:16, nh4cl:1.76, mgcl2:2, na2co3:0.5, temp:192.349, time:258, sl:31.2},
    {run:17, nh4cl:2, mgcl2:2, na2co3:0.5, temp:150, time:60, sl:20},
    {run:18, nh4cl:0.5, mgcl2:0.8225, na2co3:1.25, temp:166.25, time:374.6, sl:20},
    {run:19, nh4cl:2, mgcl2:0.5, na2co3:0.5, temp:200, time:60, sl:40},
    {run:20, nh4cl:0.5, mgcl2:0.8225, na2co3:1.25, temp:166.25, time:374.6, sl:20},
    {run:21, nh4cl:0.5, mgcl2:0.5, na2co3:0.56, temp:200, time:308.6, sl:32},
    {run:22, nh4cl:1.17822, mgcl2:1.38614, na2co3:0.5, temp:173.546, time:463.729, sl:20},
    {run:23, nh4cl:0.5, mgcl2:1.3925, na2co3:2, temp:150, time:60, sl:22},
    {run:24, nh4cl:1.355, mgcl2:2, na2co3:1.4, temp:150, time:60, sl:40},
    {run:25, nh4cl:1.4525, mgcl2:0.5, na2co3:1.07, temp:150, time:163.4, sl:27.5},
    {run:26, nh4cl:1.055, mgcl2:1.175, na2co3:0.5, temp:182.5, time:60, sl:22},
    {run:27, nh4cl:1.46, mgcl2:1.7, na2co3:1.1675, temp:150, time:500, sl:27.8},
    {run:28, nh4cl:0.5, mgcl2:0.575, na2co3:1.4, temp:170, time:60, sl:40},
    {run:29, nh4cl:2, mgcl2:1.055, na2co3:0.5, temp:200, time:500, sl:40},
    {run:30, nh4cl:0.5, mgcl2:2, na2co3:1.46, temp:200, time:60, sl:30},
    {run:31, nh4cl:1.3025, mgcl2:2, na2co3:1.9925, temp:174.25, time:308.6, sl:20},
    {run:32, nh4cl:0.89274, mgcl2:1.3925, na2co3:0.5, temp:196, time:60, sl:40},
    {run:33, nh4cl:1.2083, mgcl2:1.175, na2co3:2, temp:200, time:214, sl:40},
    {run:34, nh4cl:0.5, mgcl2:0.5, na2co3:0.5, temp:150, time:500, sl:40},
    {run:35, nh4cl:2, mgcl2:0.5, na2co3:0.5, temp:175.75, time:500, sl:21},
    {run:36, nh4cl:2, mgcl2:1.2125, na2co3:1.265, temp:200, time:297.6, sl:20},
    {run:37, nh4cl:2, mgcl2:0.5, na2co3:2, temp:150, time:500, sl:20},
    {run:38, nh4cl:0.83, mgcl2:1.0325, na2co3:2, temp:194.25, time:500, sl:28}
];

function generateRSMMatrix() {
    return RSM_DESIGN.map(row => {
        const pred = estimateREE(row.nh4cl, row.mgcl2, row.na2co3, row.temp, row.time, row.sl);
        const vol = row.sl * 5.0; // Vol = S/L * 5
        const vol_L = vol / 1000.0;
        const wt_nh4cl = row.nh4cl * 53.49 * vol_L;
        const wt_mgcl2 = row.mgcl2 * 95.21 * vol_L;
        const wt_na2co3 = row.na2co3 * 105.99 * vol_L;
        const total_g = wt_nh4cl + wt_mgcl2 + wt_na2co3;
        return {
            run: row.run,
            actual: { 
                nh4cl: row.nh4cl, 
                mgcl2: row.mgcl2, 
                na2co3: row.na2co3, 
                temp: row.temp, 
                time: row.time, 
                sl: row.sl, 
                vol,
                wt_nh4cl,
                wt_mgcl2,
                wt_na2co3,
                total_g
            },
            pred,
            isCenter: false
        };
    });
}

// ──────────────────────────────────────────
//  Particle Background
// ──────────────────────────────────────────
function initParticles() {
    const canvas = document.getElementById('particleCanvas');
    const ctx = canvas.getContext('2d');
    let particles = [];
    const PARTICLE_COUNT = 60;

    function resize() {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);

    class Particle {
        constructor() { this.reset(); }
        reset() {
            this.x = Math.random() * canvas.width;
            this.y = Math.random() * canvas.height;
            this.vx = (Math.random() - 0.5) * 0.3;
            this.vy = (Math.random() - 0.5) * 0.3;
            this.radius = Math.random() * 2 + 0.5;
            this.alpha = Math.random() * 0.3 + 0.05;
            this.color = Math.random() > 0.5 ? '0, 212, 255' : '0, 255, 136';
        }
        update() {
            this.x += this.vx;
            this.y += this.vy;
            if (this.x < 0 || this.x > canvas.width) this.vx *= -1;
            if (this.y < 0 || this.y > canvas.height) this.vy *= -1;
        }
        draw() {
            ctx.beginPath();
            ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(${this.color}, ${this.alpha})`;
            ctx.fill();
        }
    }

    for (let i = 0; i < PARTICLE_COUNT; i++) {
        particles.push(new Particle());
    }

    function animate() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        for (const p of particles) {
            p.update();
            p.draw();
        }
        // Draw connections
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 150) {
                    ctx.beginPath();
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.strokeStyle = `rgba(0, 212, 255, ${0.04 * (1 - dist / 150)})`;
                    ctx.lineWidth = 0.5;
                    ctx.stroke();
                }
            }
        }
        requestAnimationFrame(animate);
    }
    animate();
}

// ──────────────────────────────────────────
//  Animated Counter
// ──────────────────────────────────────────
function animateCounter(element, target, decimals = 2, duration = 800) {
    const start = parseFloat(element.textContent) || 0;
    const diff = target - start;
    const startTime = performance.now();

    function step(now) {
        const elapsed = now - startTime;
        const progress = Math.min(elapsed / duration, 1);
        // Ease out cubic
        const ease = 1 - Math.pow(1 - progress, 3);
        const current = start + diff * ease;
        element.textContent = current.toFixed(decimals);
        if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}

// ──────────────────────────────────────────
//  Gauge Arc Update
// ──────────────────────────────────────────
function updateGaugeArc(arcId, percentage, maxVal = 85) {
    const arc = document.getElementById(arcId);
    if (!arc) return;
    const totalLen = 251.33; // approximate semicircle arc length for r=80
    const fraction = Math.min(percentage / maxVal, 1);
    const dashLen = fraction * totalLen;
    arc.style.transition = 'stroke-dasharray 1s cubic-bezier(0.4,0,0.2,1)';
    arc.setAttribute('stroke-dasharray', `${dashLen} ${totalLen}`);
}

// ──────────────────────────────────────────
//  Chart Instances
// ──────────────────────────────────────────
let radarChart, responseChart, barChart;
let comparisonChartREE, comparisonChartR2, comparisonChartR3;

const chartDefaultOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: {
            labels: {
                color: 'rgba(240,240,248,0.65)',
                font: { family: "'Inter', sans-serif", size: 11 }
            }
        }
    }
};

function chartGridColor() {
    return 'rgba(255,255,255,0.05)';
}
function chartTickColor() {
    return 'rgba(240,240,248,0.4)';
}

// ──────────────────────────────────────────
//  Initialize Charts
// ──────────────────────────────────────────
function initCharts() {
    // Radar Chart
    const radarCtx = document.getElementById('radarChart').getContext('2d');
    radarChart = new Chart(radarCtx, {
        type: 'radar',
        data: {
            labels: ['NH₄Cl', 'MgCl₂', 'Na₂CO₃', 'Temp', 'Time'],
            datasets: [{
                label: 'Factor Contribution',
                data: [0, 0, 0, 0, 0],
                backgroundColor: 'rgba(0, 212, 255, 0.12)',
                borderColor: 'rgba(0, 212, 255, 0.7)',
                borderWidth: 2,
                pointBackgroundColor: '#00d4ff',
                pointBorderColor: '#fff',
                pointRadius: 5,
                pointHoverRadius: 7
            }]
        },
        options: {
            ...chartDefaultOptions,
            scales: {
                r: {
                    angleLines: { color: 'rgba(255,255,255,0.06)' },
                    grid: { color: 'rgba(255,255,255,0.06)' },
                    pointLabels: {
                        color: 'rgba(240,240,248,0.7)',
                        font: { family: "'Inter', sans-serif", size: 12, weight: 500 }
                    },
                    ticks: {
                        color: 'rgba(240,240,248,0.3)',
                        backdropColor: 'transparent',
                        font: { size: 9 }
                    },
                    suggestedMin: 0,
                    suggestedMax: 100
                }
            }
        }
    });

    // Response Chart
    const responseCtx = document.getElementById('responseChart').getContext('2d');
    responseChart = new Chart(responseCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'REE %',
                data: [],
                borderColor: '#00d4ff',
                backgroundColor: 'rgba(0, 212, 255, 0.08)',
                borderWidth: 2.5,
                pointRadius: 0,
                pointHoverRadius: 5,
                tension: 0.4,
                fill: true
            }, {
                label: 'R₃ (%)',
                data: [],
                borderColor: '#00ff88',
                backgroundColor: 'rgba(0, 255, 136, 0.05)',
                borderWidth: 2,
                pointRadius: 0,
                pointHoverRadius: 5,
                tension: 0.4,
                fill: false
            }]
        },
        options: {
            ...chartDefaultOptions,
            scales: {
                x: {
                    grid: { color: chartGridColor() },
                    ticks: { color: chartTickColor(), font: { size: 10 } }
                },
                y: {
                    grid: { color: chartGridColor() },
                    ticks: { color: chartTickColor(), font: { size: 10 } },
                    title: {
                        display: true,
                        text: 'Value',
                        color: chartTickColor(),
                        font: { size: 11 }
                    }
                }
            },
            interaction: {
                mode: 'index',
                intersect: false
            }
        }
    });

    // Bar Chart
    const barCtx = document.getElementById('barChart').getContext('2d');
    barChart = new Chart(barCtx, {
        type: 'bar',
        data: {
            labels: ['REE %', 'R₂ (mg/L)', 'R₃ (%)'],
            datasets: [{
                label: 'Predicted Values',
                data: [0, 0, 0],
                backgroundColor: [
                    'rgba(255, 140, 0, 0.6)',
                    'rgba(0, 212, 255, 0.6)',
                    'rgba(0, 255, 136, 0.6)'
                ],
                borderColor: [
                    'rgba(255, 140, 0, 0.9)',
                    'rgba(0, 212, 255, 0.9)',
                    'rgba(0, 255, 136, 0.9)'
                ],
                borderWidth: 2,
                borderRadius: 8,
                borderSkipped: false
            }]
        },
        options: {
            ...chartDefaultOptions,
            scales: {
                x: {
                    grid: { color: chartGridColor() },
                    ticks: { color: chartTickColor(), font: { size: 11, weight: 500 } }
                },
                y: {
                    grid: { color: chartGridColor() },
                    ticks: { color: chartTickColor(), font: { size: 10 } },
                    beginAtZero: true
                }
            },
            plugins: {
                ...chartDefaultOptions.plugins,
                legend: { display: false }
            }
        }
    });
}

// ──────────────────────────────────────────
//  Update Charts
// ──────────────────────────────────────────
function updateRadarChart(nh4cl, mgcl2, na2co3, temp, time, sl) {
    const center = estimateREE(FACTOR_RANGES.nh4cl.center, FACTOR_RANGES.mgcl2.center,
        FACTOR_RANGES.na2co3.center, FACTOR_RANGES.temp.center, FACTOR_RANGES.time.center, FACTOR_RANGES.sl.center);
    const f1 = estimateREE(nh4cl, FACTOR_RANGES.mgcl2.center, FACTOR_RANGES.na2co3.center,
        FACTOR_RANGES.temp.center, FACTOR_RANGES.time.center, FACTOR_RANGES.sl.center);
    const f2 = estimateREE(FACTOR_RANGES.nh4cl.center, mgcl2, FACTOR_RANGES.na2co3.center,
        FACTOR_RANGES.temp.center, FACTOR_RANGES.time.center, FACTOR_RANGES.sl.center);
    const f3 = estimateREE(FACTOR_RANGES.nh4cl.center, FACTOR_RANGES.mgcl2.center, na2co3,
        FACTOR_RANGES.temp.center, FACTOR_RANGES.time.center, FACTOR_RANGES.sl.center);
    const f4 = estimateREE(FACTOR_RANGES.nh4cl.center, FACTOR_RANGES.mgcl2.center,
        FACTOR_RANGES.na2co3.center, temp, FACTOR_RANGES.time.center, FACTOR_RANGES.sl.center);
    const f5 = estimateREE(FACTOR_RANGES.nh4cl.center, FACTOR_RANGES.mgcl2.center,
        FACTOR_RANGES.na2co3.center, FACTOR_RANGES.temp.center, time, FACTOR_RANGES.sl.center);
    const f6 = estimateREE(FACTOR_RANGES.nh4cl.center, FACTOR_RANGES.mgcl2.center,
        FACTOR_RANGES.na2co3.center, FACTOR_RANGES.temp.center, FACTOR_RANGES.time.center, sl);
    const deltas = [
        Math.abs(f1.ree_pct - center.ree_pct),
        Math.abs(f2.ree_pct - center.ree_pct),
        Math.abs(f3.ree_pct - center.ree_pct),
        Math.abs(f4.ree_pct - center.ree_pct),
        Math.abs(f5.ree_pct - center.ree_pct),
        Math.abs(f6.ree_pct - center.ree_pct)
    ];
    const maxDelta = Math.max(...deltas, 0.01);
    const normalized = deltas.map(d => (d / maxDelta) * 100);
    radarChart.data.datasets[0].data = normalized;
    radarChart.update('none');
}

function updateResponseChart(factor, nh4cl, mgcl2, na2co3, temp, time, sl) {
    const range = FACTOR_RANGES[factor];
    const nPoints = 50;
    const step = (range.max - range.min) / (nPoints - 1);
    const labels = [];
    const reeData = [];
    const r3Data = [];
    for (let i = 0; i < nPoints; i++) {
        const val = range.min + i * step;
        labels.push(val.toFixed(factor === 'temp' || factor === 'time' || factor === 'sl' ? 0 : 2));
        const args = { nh4cl, mgcl2, na2co3, temp, time, sl };
        args[factor] = val;
        const res = estimateREE(args.nh4cl, args.mgcl2, args.na2co3, args.temp, args.time, args.sl);
        reeData.push(res.ree_pct);
        r3Data.push(res.R3);
    }

    responseChart.data.labels = labels;
    responseChart.data.datasets[0].data = reeData;
    responseChart.data.datasets[1].data = r3Data;
    responseChart.options.scales.x.title = {
        display: true,
        text: FACTOR_NAMES[factor],
        color: chartTickColor(),
        font: { size: 11 }
    };
    responseChart.update('none');
}

function updateBarChart(ree, r2, r3) {
    barChart.data.datasets[0].data = [ree, r2, r3];
    barChart.update('none');
}

// ──────────────────────────────────────────
//  Derived Values
// ──────────────────────────────────────────
function updateDerivedValues(nh4cl, mgcl2, na2co3, sl) {
    const vol_mL = sl * 5.0;
    const vol_L = vol_mL / 1000;
    const wt_nh4cl = nh4cl * REACTOR.molarMass.NH4Cl * vol_L;
    const wt_mgcl2 = mgcl2 * REACTOR.molarMass.MgCl2 * vol_L;
    const wt_na2co3 = na2co3 * REACTOR.molarMass.Na2CO3 * vol_L;
    const total = wt_nh4cl + wt_mgcl2 + wt_na2co3;
    document.getElementById('dv_volume').textContent = vol_mL.toFixed(0) + ' mL';
    document.getElementById('dv_wt_nh4cl').textContent = wt_nh4cl.toFixed(2) + ' g';
    document.getElementById('dv_wt_mgcl2').textContent = wt_mgcl2.toFixed(2) + ' g';
    document.getElementById('dv_wt_na2co3').textContent = wt_na2co3.toFixed(2) + ' g';
    document.getElementById('dv_total_reagent').textContent = total.toFixed(2) + ' g';
}

// ──────────────────────────────────────────
//  Slider + Input Sync
// ──────────────────────────────────────────
const paramFields = ['nh4cl', 'mgcl2', 'na2co3', 'temp', 'time', 'sl'];

function syncSliderAndInput(name) {
    const slider = document.getElementById(`slider_${name}`);
    const numInput = document.getElementById(`num_${name}`);
    slider.addEventListener('input', () => { numInput.value = slider.value; updateDerivedOnChange(); });
    numInput.addEventListener('input', () => {
        let val = parseFloat(numInput.value);
        if (!isNaN(val)) { val = Math.min(Math.max(val, parseFloat(slider.min)), parseFloat(slider.max)); slider.value = val; }
        updateDerivedOnChange();
    });
    numInput.addEventListener('blur', () => {
        let val = parseFloat(numInput.value);
        if (isNaN(val)) val = parseFloat(slider.value);
        val = Math.min(Math.max(val, parseFloat(slider.min)), parseFloat(slider.max));
        numInput.value = val; slider.value = val; updateDerivedOnChange();
    });
}

function updateDerivedOnChange() {
    const nh4cl = parseFloat(document.getElementById('num_nh4cl').value) || 1.25;
    const mgcl2 = parseFloat(document.getElementById('num_mgcl2').value) || 1.25;
    const na2co3 = parseFloat(document.getElementById('num_na2co3').value) || 1.25;
    const sl = parseFloat(document.getElementById('num_sl').value) || 30;
    updateDerivedValues(nh4cl, mgcl2, na2co3, sl);
}

function getInputValues() {
    return {
        nh4cl: parseFloat(document.getElementById('num_nh4cl').value) || 1.25,
        mgcl2: parseFloat(document.getElementById('num_mgcl2').value) || 1.25,
        na2co3: parseFloat(document.getElementById('num_na2co3').value) || 1.25,
        temp: parseFloat(document.getElementById('num_temp').value) || 175,
        time: parseFloat(document.getElementById('num_time').value) || 280,
        sl: parseFloat(document.getElementById('num_sl').value) || 30
    };
}

// ──────────────────────────────────────────
//  Predict Action
// ──────────────────────────────────────────
function runPrediction() {
    const { nh4cl, mgcl2, na2co3, temp, time, sl } = getInputValues();
    const result = estimateREE(nh4cl, mgcl2, na2co3, temp, time, sl);
    animateCounter(document.getElementById('resultVal_ree'), result.ree_pct, 2, 900);
    animateCounter(document.getElementById('resultVal_r2'), result.R2, 2, 900);
    animateCounter(document.getElementById('resultVal_r3'), result.R3, 2, 900);
    updateGaugeArc('gaugeArc_ree', result.ree_pct, 88);
    setTimeout(() => {
        document.getElementById('resultBar_r2').style.width = `${Math.min(result.R2 / 14 * 100, 100)}%`;
        document.getElementById('resultBar_r3').style.width = `${Math.min(result.R3 / 85 * 100, 100)}%`;
    }, 50);
    document.querySelectorAll('.result-card').forEach(card => {
        card.style.animation = 'none'; card.offsetHeight; card.style.animation = 'fadeInUp 0.5s ease both';
    });
    updateRadarChart(nh4cl, mgcl2, na2co3, temp, time, sl);
    const selectedFactor = document.getElementById('responseFactor').value;
    updateResponseChart(selectedFactor, nh4cl, mgcl2, na2co3, temp, time, sl);
    updateBarChart(result.ree_pct, result.R2, result.R3);
}

// ──────────────────────────────────────────
//  DOE Table
// ──────────────────────────────────────────
let doeData = [];
let sortState = { col: null, asc: true };

function renderDOETable() {
    const tbody = document.getElementById('doeTableBody');
    tbody.innerHTML = '';

    for (const row of doeData) {
        const tr = document.createElement('tr');
        tr.innerHTML = `
            <td>${row.run}</td>
            <td>${row.actual.nh4cl.toFixed(2)}</td>
            <td>${row.actual.mgcl2.toFixed(2)}</td>
            <td>${row.actual.na2co3.toFixed(2)}</td>
            <td>${row.actual.temp.toFixed(1)}</td>
            <td>${row.actual.time.toFixed(1)}</td>
            <td>${row.actual.sl.toFixed(1)}</td>
            <td>${row.actual.vol.toFixed(0)}</td>
            <td>${row.actual.wt_nh4cl.toFixed(3)}</td>
            <td>${row.actual.wt_mgcl2.toFixed(3)}</td>
            <td>${row.actual.wt_na2co3.toFixed(3)}</td>
            <td>${row.actual.total_g.toFixed(3)}</td>
            <td>${row.pred.ree_pct.toFixed(2)}</td>
            <td>${row.pred.R2.toFixed(3)}</td>
            <td>${row.pred.R3.toFixed(2)}</td>
        `;
        tbody.appendChild(tr);
    }
}

function sortDOETable(col) {
    // Clear sort classes
    document.querySelectorAll('#doeTable thead th').forEach(th => {
        th.classList.remove('sort-asc', 'sort-desc');
    });

    if (sortState.col === col) {
        sortState.asc = !sortState.asc;
    } else {
        sortState.col = col;
        sortState.asc = true;
    }

    const colMap = {
        run: r => r.run,
        nh4cl: r => r.actual.nh4cl,
        mgcl2: r => r.actual.mgcl2,
        na2co3: r => r.actual.na2co3,
        temp: r => r.actual.temp,
        time: r => r.actual.time,
        sl: r => r.actual.sl,
        vol: r => r.actual.vol,
        wt_nh4cl: r => r.actual.wt_nh4cl,
        wt_mgcl2: r => r.actual.wt_mgcl2,
        wt_na2co3: r => r.actual.wt_na2co3,
        total_g: r => r.actual.total_g,
        ree: r => r.pred.ree_pct,
        r2: r => r.pred.R2,
        r3: r => r.pred.R3
    };

    const accessor = colMap[col];
    if (accessor) {
        doeData.sort((a, b) => {
            const va = accessor(a), vb = accessor(b);
            return sortState.asc ? va - vb : vb - va;
        });
    }

    const th = document.querySelector(`#doeTable thead th[data-col="${col}"]`);
    if (th) th.classList.add(sortState.asc ? 'sort-asc' : 'sort-desc');

    renderDOETable();
}

// ──────────────────────────────────────────
//  Actual Data Entry
// ──────────────────────────────────────────
function renderActualTable() {
    const tbody = document.getElementById('actualTableBody');
    tbody.innerHTML = '';

    const matrixData = generateRSMMatrix();
    for (const row of matrixData) {
        const tr = document.createElement('tr');
        if (row.isCenter) tr.classList.add('center-point');

        tr.innerHTML = `
            <td>${row.run}</td>
            <td>${row.actual.nh4cl.toFixed(2)}</td>
            <td>${row.actual.mgcl2.toFixed(2)}</td>
            <td>${row.actual.na2co3.toFixed(2)}</td>
            <td>${row.actual.temp.toFixed(1)}</td>
            <td>${row.actual.time.toFixed(1)}</td>
            <td>${row.actual.sl.toFixed(1)}</td>
            <td>${row.pred.ree_pct.toFixed(2)}</td>
            <td><input type="number" class="num-input actual-input" id="act_ree_${row.run}" step="0.01" placeholder="—"></td>
            <td>${row.pred.R2.toFixed(3)}</td>
            <td><input type="number" class="num-input actual-input" id="act_r2_${row.run}" step="0.001" placeholder="—"></td>
            <td>${row.pred.R3.toFixed(2)}</td>
            <td><input type="number" class="num-input actual-input" id="act_r3_${row.run}" step="0.01" placeholder="—"></td>
        `;
        tbody.appendChild(tr);
    }
}

function loadSampleData() {
    const matrixData = generateRSMMatrix();
    for (const row of matrixData) {
        // Generate sample data: predicted ± noise
        const noise = () => (Math.random() - 0.5) * 0.1; // ±5% relative noise
        const reeActual = row.pred.ree_pct * (1 + noise());
        const r2Actual = row.pred.R2 * (1 + noise());
        const r3Actual = row.pred.R3 * (1 + noise());

        const reeInput = document.getElementById(`act_ree_${row.run}`);
        const r2Input = document.getElementById(`act_r2_${row.run}`);
        const r3Input = document.getElementById(`act_r3_${row.run}`);

        if (reeInput) reeInput.value = Math.max(0, reeActual).toFixed(2);
        if (r2Input) r2Input.value = Math.max(0, r2Actual).toFixed(3);
        if (r3Input) r3Input.value = Math.max(0, r3Actual).toFixed(2);
    }
}

function clearActualData() {
    document.querySelectorAll('.actual-input').forEach(input => {
        input.value = '';
    });
    document.getElementById('metricsPanel').classList.add('hidden');
}

// ──────────────────────────────────────────
//  Metrics Calculation
// ──────────────────────────────────────────
function calculateMetrics() {
    const matrixData = generateRSMMatrix();
    const pairs = { ree: [], r2: [], r3: [] };

    for (const row of matrixData) {
        const reeVal = parseFloat(document.getElementById(`act_ree_${row.run}`)?.value);
        const r2Val = parseFloat(document.getElementById(`act_r2_${row.run}`)?.value);
        const r3Val = parseFloat(document.getElementById(`act_r3_${row.run}`)?.value);

        if (!isNaN(reeVal)) pairs.ree.push({ pred: row.pred.ree_pct, actual: reeVal });
        if (!isNaN(r2Val)) pairs.r2.push({ pred: row.pred.R2, actual: r2Val });
        if (!isNaN(r3Val)) pairs.r3.push({ pred: row.pred.R3, actual: r3Val });
    }

    function computeStats(data) {
        if (data.length < 2) return { mae: NaN, rmse: NaN, r2: NaN };
        const n = data.length;
        let sumAE = 0, sumSE = 0;
        let meanActual = 0;

        for (const d of data) meanActual += d.actual;
        meanActual /= n;

        let ssTot = 0, ssRes = 0;
        for (const d of data) {
            const err = d.pred - d.actual;
            sumAE += Math.abs(err);
            sumSE += err * err;
            ssTot += (d.actual - meanActual) ** 2;
            ssRes += err * err;
        }

        return {
            mae: sumAE / n,
            rmse: Math.sqrt(sumSE / n),
            r2: ssTot > 0 ? 1 - ssRes / ssTot : NaN
        };
    }

    const statsREE = computeStats(pairs.ree);
    const statsR2 = computeStats(pairs.r2);
    const statsR3 = computeStats(pairs.r3);

    // Display metrics
    document.getElementById('metric_ree_mae').textContent = isNaN(statsREE.mae) ? '—' : statsREE.mae.toFixed(3);
    document.getElementById('metric_ree_rmse').textContent = isNaN(statsREE.rmse) ? '—' : statsREE.rmse.toFixed(3);
    document.getElementById('metric_ree_r2').textContent = isNaN(statsREE.r2) ? '—' : statsREE.r2.toFixed(4);

    document.getElementById('metric_r2_mae').textContent = isNaN(statsR2.mae) ? '—' : statsR2.mae.toFixed(4);
    document.getElementById('metric_r2_rmse').textContent = isNaN(statsR2.rmse) ? '—' : statsR2.rmse.toFixed(4);
    document.getElementById('metric_r2_r2').textContent = isNaN(statsR2.r2) ? '—' : statsR2.r2.toFixed(4);

    document.getElementById('metric_r3_mae').textContent = isNaN(statsR3.mae) ? '—' : statsR3.mae.toFixed(3);
    document.getElementById('metric_r3_rmse').textContent = isNaN(statsR3.rmse) ? '—' : statsR3.rmse.toFixed(3);
    document.getElementById('metric_r3_r2').textContent = isNaN(statsR3.r2) ? '—' : statsR3.r2.toFixed(4);

    // Show panel
    document.getElementById('metricsPanel').classList.remove('hidden');

    // Update comparison charts
    updateComparisonCharts(pairs);
}

// ──────────────────────────────────────────
//  Comparison Charts (Predicted vs Actual)
// ──────────────────────────────────────────
function createComparisonChart(canvasId, label, data, color) {
    const ctx = document.getElementById(canvasId).getContext('2d');

    // Destroy existing if any
    const existingChart = Chart.getChart(canvasId);
    if (existingChart) existingChart.destroy();

    if (data.length === 0) return null;

    const preds = data.map(d => d.pred);
    const actuals = data.map(d => d.actual);
    const allVals = [...preds, ...actuals];
    const minVal = Math.min(...allVals) * 0.9;
    const maxVal = Math.max(...allVals) * 1.1;

    return new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: `${label}`,
                    data: data.map(d => ({ x: d.actual, y: d.pred })),
                    backgroundColor: color + '99',
                    borderColor: color,
                    borderWidth: 1.5,
                    pointRadius: 4,
                    pointHoverRadius: 6
                },
                {
                    label: 'Perfect fit',
                    data: [{ x: minVal, y: minVal }, { x: maxVal, y: maxVal }],
                    borderColor: 'rgba(255,255,255,0.2)',
                    borderDash: [5, 5],
                    borderWidth: 1.5,
                    pointRadius: 0,
                    showLine: true,
                    type: 'line'
                }
            ]
        },
        options: {
            ...chartDefaultOptions,
            scales: {
                x: {
                    grid: { color: chartGridColor() },
                    ticks: { color: chartTickColor(), font: { size: 9 } },
                    title: { display: true, text: 'Actual', color: chartTickColor(), font: { size: 10 } },
                    min: minVal, max: maxVal
                },
                y: {
                    grid: { color: chartGridColor() },
                    ticks: { color: chartTickColor(), font: { size: 9 } },
                    title: { display: true, text: 'Predicted', color: chartTickColor(), font: { size: 10 } },
                    min: minVal, max: maxVal
                }
            },
            plugins: {
                ...chartDefaultOptions.plugins,
                legend: { display: false }
            },
            aspectRatio: 1
        }
    });
}

function updateComparisonCharts(pairs) {
    comparisonChartREE = createComparisonChart('comparisonChart_ree', 'REE %', pairs.ree, '#ff8c00');
    comparisonChartR2 = createComparisonChart('comparisonChart_r2', 'R₂ (mg/L)', pairs.r2, '#00d4ff');
    comparisonChartR3 = createComparisonChart('comparisonChart_r3', 'R₃ (%)', pairs.r3, '#00ff88');
}

// ──────────────────────────────────────────
//  Initialization
// ──────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    // Init particles
    initParticles();

    // Init slider-input sync
    paramFields.forEach(syncSliderAndInput);

    // Init derived values
    updateDerivedOnChange();

    // Init charts
    initCharts();

    // Generate DOE matrix
    doeData = generateRSMMatrix();
    renderDOETable();
    renderActualTable();

    document.getElementById('predictBtn').addEventListener('click', runPrediction);
    document.getElementById('responseFactor').addEventListener('change', () => {
        const { nh4cl, mgcl2, na2co3, temp, time, sl } = getInputValues();
        const factor = document.getElementById('responseFactor').value;
        updateResponseChart(factor, nh4cl, mgcl2, na2co3, temp, time, sl);
    });

    // DOE table sorting
    document.querySelectorAll('#doeTable thead th.sortable').forEach(th => {
        th.addEventListener('click', () => {
            sortDOETable(th.dataset.col);
        });
    });

    // Actual data buttons
    document.getElementById('loadSampleDataBtn').addEventListener('click', loadSampleData);
    document.getElementById('clearActualDataBtn').addEventListener('click', clearActualData);
    document.getElementById('calcMetricsBtn').addEventListener('click', calculateMetrics);

    // Run initial prediction
    runPrediction();

    // Animate sections on scroll
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('animate-in');
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.1 });

    document.querySelectorAll('section').forEach(sec => observer.observe(sec));
});
