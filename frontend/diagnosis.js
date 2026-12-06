/* SenseFusion failure diagnosis, Failure Lab scenarios and reliability: the browser copy of
   sensefusion/diagnosis.py, scenarios.py and reliability.py. The dashboard uses it only when it cannot reach the server
   (server mode shows what the server computed). tests/diagnosis_cases.json is checked against BOTH copies, and the constant
   tables below are compared with the Python ones, so the two cannot drift apart silently.
   Rules in one place: a signal is DIRECT (a measurement or log that names the cause) or INDIRECT (circumstantial).
   Confirmed = direct evidence from >= 2 independent channels and no other category with direct evidence.
   Suspected = some evidence, not enough to confirm. Unknown = nothing reported, or conflicting / tied evidence.
   A channel that is not reported is "not reported", never "fine". Confidence is an ordinal label with a stated basis, not a probability. */
const SFD = (() => {
  const T = {
 "LABEL": {
  "power": "Power Failure",
  "network": "Network Failure",
  "hardware": "Sensor Hardware Failure",
  "environmental": "Environmental Stress",
  "firmware": "Firmware / Software Failure",
  "data_quality": "Data Quality Anomaly",
  "unknown": "Unknown Failure"
 },
 "SCOPE": {
  "power": "Battery, voltage, power supply or wiring",
  "network": "Wi-Fi, gateway, connectivity or MQTT",
  "hardware": "Damaged, disconnected or faulty sensor",
  "environmental": "Temperature, humidity, dust or vibration",
  "firmware": "Crashes, configuration or processing issues",
  "data_quality": "Stuck, noisy, invalid or drifting readings",
  "unknown": "Not enough diagnostic evidence"
 },
 "CHANNELS": {
  "hb": "heartbeat",
  "volt": "supply voltage",
  "link": "network status",
  "selftest": "self-test",
  "env": "environment",
  "logs": "device logs"
 },
 "LOGS": {
  "BROWNOUT": [
   "power",
   "Brown-out reset logged by the device."
  ],
  "WDT_RESET": [
   "firmware",
   "Watchdog reset logged: the firmware stopped responding and was restarted."
  ],
  "CRASH": [
   "firmware",
   "Firmware crash logged."
  ],
  "CONFIG_ERROR": [
   "firmware",
   "Configuration error logged."
  ],
  "I2C_NACK": [
   "hardware",
   "Bus error logged: the sensor did not answer (I2C NACK)."
  ],
  "SENSOR_FAULT": [
   "hardware",
   "Sensor fault logged by the driver."
  ],
  "TEMP_WARN": [
   "environmental",
   "Over-temperature warning logged by the device."
  ]
 },
 "ACTIONS": {
  "power": [
   "Inspect the power supply and wiring.",
   [
    "Measure the supply voltage at the sensor while it runs.",
    "Check the battery or adapter, connectors and cable runs for damage or loose contacts.",
    "Replace parts only after a measurement shows the supply is out of range."
   ]
  ],
  "network": [
   "Check the gateway and connectivity.",
   [
    "Check that the gateway and its uplink are powered and reachable.",
    "Check Wi-Fi signal at the sensor and the MQTT broker connection and credentials.",
    "Move the sensor or the access point closer if the signal is weak."
   ]
  ],
  "hardware": [
   "Inspect the sensor and run self-tests.",
   [
    "Check the sensor's connector and cable, and reseat it.",
    "Run the device self-test and read the error code.",
    "Swap in a known-good sensor to separate a damaged sensor from its channel."
   ]
  ],
  "environmental": [
   "Check operating conditions.",
   [
    "Compare temperature, humidity, dust and vibration at the sensor with its rated limits.",
    "Improve ventilation, shielding or mounting if a limit is exceeded.",
    "Re-check the readings once conditions are back within rating."
   ]
  ],
  "firmware": [
   "Inspect logs and configuration.",
   [
    "Read the device logs around the first reset or crash.",
    "Check the configuration and the firmware version against the last known good one.",
    "Roll back or update the firmware if the fault repeats."
   ]
  ],
  "data_quality": [
   "Check calibration and measurement consistency.",
   [
    "Compare the sensor with a reference instrument.",
    "Check calibration date and offsets, and whether the readings repeat or jump without a physical reason.",
    "Recalibrate or replace the sensor if it stays inconsistent."
   ]
  ],
  "unknown": [
   "Inspect power, connectivity and sensor hardware.",
   [
    "Check the power supply and wiring first.",
    "Check the gateway, Wi-Fi and MQTT connection.",
    "Inspect the sensor and its connector, then enable heartbeat, voltage and log reporting so the next failure can be diagnosed."
   ]
  ]
 },
 "CATS": [
  "power",
  "network",
  "hardware",
  "environmental",
  "firmware",
  "data_quality",
  "unknown"
 ],
 "TITLE": {
  "power": "Power failure",
  "network": "Network failure",
  "hardware": "Sensor hardware failure",
  "environmental": "Environmental stress",
  "firmware": "Firmware / software failure",
  "data_quality": "Data quality anomaly (drift)",
  "unknown": "Unknown failure"
 },
 "DESC": {
  "power": "Supply voltage sags, then the sensor browns out and goes silent.",
  "network": "Signal weakens, then the gateway link drops and the sensor goes silent.",
  "hardware": "The sensor stops answering on its bus; the device itself stays alive.",
  "environmental": "Enclosure heats past its rating; readings turn noisy.",
  "firmware": "The firmware crashes and reboots in a loop; no data is published.",
  "data_quality": "Readings drift downward while every device signal looks normal. Only detectable where other sensors can contradict it.",
  "unknown": "The sensor goes silent and no diagnostic telemetry exists."
 }
};
  const ROOT = ['power', 'network', 'hardware', 'environmental', 'firmware'], DQ = ['invalid', 'impossible', 'stuck', 'degraded'];
  const V_NOM = 3.3, V_MIN = 2.7, V_LOW = 3.0, RSSI_WEAK = -85, ENV_WARN = .9, RESET_LOOP = 3;
  const ev = (src, strength, text) => ({src, strength, text});
  const nd = h => h.filter(e => e.strength === 'direct').length, ns = h => new Set(h.map(e => e.src)).size;

  function collect(tele, avail) {
    const hits = {power: [], network: [], hardware: [], environmental: [], firmware: []}, ruled = [], normal = [];
    const add = (c, ...a) => hits[c].push(ev(...a));
    const v = tele.volt;
    if (v != null) {
      if (v < V_MIN) add('power', 'voltage', 'direct', `Supply voltage ${v.toFixed(2)} V is below the ${V_MIN} V minimum operating voltage.`);
      else if (v < V_LOW) add('power', 'voltage', 'indirect', `Supply voltage ${v.toFixed(2)} V is sagging (nominal ${V_NOM} V).`);
    }
    const link = tele.link;
    if (link) {
      if (link.gateway === 'down') add('network', 'gateway', 'direct', 'The gateway reports its uplink is down.');
      if (link.mqtt === 'disconnected') add('network', 'mqtt', 'direct', 'The MQTT broker reports this client disconnected (keep-alive timeout).');
      if (link.rssi != null && link.rssi < RSSI_WEAK) add('network', 'signal', 'indirect', `Signal strength ${Math.round(link.rssi)} dBm is weak (below ${RSSI_WEAK} dBm).`);
    }
    const hb = tele.hb, alive = !!hb && hb.state === 'alive', resets = hb ? hb.resets : null;
    if (resets != null && resets >= RESET_LOOP) add('firmware', 'heartbeat', 'direct', `The device has rebooted ${resets} times (reboot loop).`);
    const st = tele.selftest, stOk = !!st && st.result === 'pass';
    if (st && !stOk) add('hardware', 'selftest', 'direct', `Self-test failed (${st.code || 'no code'}).`);
    const logs = tele.logs; let fwLog = false;
    (logs || []).forEach(code => { const l = T.LOGS[code]; if (l) { add(l[0], 'logs', 'direct', l[1]); fwLog = fwLog || l[0] === 'firmware' } });
    const env = tele.env;
    if (env && env.temp_c != null) {
      const t = env.temp_c, lim = env.limit_c != null ? env.limit_c : 70;
      if (t > lim) add('environmental', 'environment', 'direct', `Enclosure temperature ${Math.round(t)} \u00b0C exceeds the ${Math.round(lim)} \u00b0C rating.`);
      else if (t >= ENV_WARN * lim) add('environmental', 'environment', 'indirect', `Enclosure temperature ${Math.round(t)} \u00b0C is close to the ${Math.round(lim)} \u00b0C rating.`);
      else normal.push(`Enclosure temperature ${Math.round(t)} \u00b0C is within the ${Math.round(lim)} \u00b0C rating.`);
    }
    if (v != null && !hits.power.length) ruled.push({category: 'power', text: `Supply voltage ${v.toFixed(2)} V is normal.`});
    if (link && link.gateway === 'up' && link.mqtt === 'connected' && !hits.network.length) ruled.push({category: 'network', text: 'The gateway is up and MQTT is connected.'});
    if (alive && !hits.power.length && !hits.network.length) {
      if (!ruled.some(r => r.category === 'power')) ruled.push({category: 'power', text: 'The device heartbeat is alive, so it has power.'});
      if (!ruled.some(r => r.category === 'network')) ruled.push({category: 'network', text: 'The device heartbeat is alive, so it is reachable.'});
    }
    if (stOk) normal.push('Self-test passed.');
    if (resets === 0) normal.push('No reboots since the sensor went quiet.');
    if (logs != null && !logs.length) normal.push('No error entries in the device log.');
    if (avail && alive && !hits.power.length && !hits.network.length) {
      const fwClean = resets === 0 && logs != null && !fwLog, text = 'The device is alive, powered and reachable but publishes no data, which points to the sensor or its firmware.';
      if (!stOk) add('hardware', 'heartbeat', 'indirect', text);
      if (!fwClean) add('firmware', 'heartbeat', 'indirect', text);
    }
    return {hits, ruled, normal};
  }

  function pick(hits) {
    const R = ROOT.filter(c => hits[c].length), D = R.filter(c => nd(hits[c]));
    if (D.length === 1) return [D[0], ns(hits[D[0]]) >= 2 ? 'confirmed' : 'suspected', R.filter(c => c !== D[0])];
    if (D.length >= 2) return [null, 'conflict', D];
    if (R.length === 1) return [R[0], 'suspected', []];
    if (R.length >= 2) return [null, 'tie', R];
    return [null, 'none', []];
  }
  const conf = (state, h) => state === 'confirmed' ? {level: nd(h) >= 2 ? 'High' : 'Moderate', basis: `${ns(h)} independent signals agree (${nd(h)} direct).`}
    : state === 'suspected' ? {level: 'Low', basis: ns(h) === 1 ? 'Based on a single signal.' : 'Based on indirect signals only.'} : null;
  const confirmText = h => `Confirmed from ${ns(h)} independent signals: ` + [...new Set(h.map(e => e.src))].sort().join(', ') + '.';
  const suspectText = h => ns(h) === 1 ? 'Based on a single signal, which is not enough to confirm the cause.' : 'Based on weaker, indirect signals, which are not enough to confirm the cause.';
  const names = (a, j) => a.map(c => T.LABEL[c]).join(j);

  function diagnose(status, facts, tele) {
    tele = tele || {}; facts = facts || {};
    const avail = status === 'offline', dq = DQ.includes(status), {hits, ruled, normal} = collect(tele, avail);
    const notReported = Object.keys(T.CHANNELS).filter(k => tele[k] == null).map(k => T.CHANNELS[k]), nRep = Object.keys(T.CHANNELS).length - notReported.length;
    const base = {simulated: !!tele.simulated, evidence: [], ruled_out: ruled, normal, not_reported: notReported, alternatives: [], confidence: null, symptom: facts.pattern || null, contributing: null};
    const out = (kind, cat, state, headline, summary, evd, alts = [], cf = null, actionCat = null, contributing = null) =>
      ({...base, kind, category: cat, label: T.LABEL[cat], status: state, headline, summary, evidence: evd, alternatives: alts.map(c => T.LABEL[c]),
        confidence: cf, action: T.ACTIONS[actionCat || cat][0], steps: T.ACTIONS[actionCat || cat][1], contributing});
    const [cat, state, others] = pick(hits);
    if (status === 'healthy') {
      const R = ROOT.filter(c => hits[c].length); if (!R.length) return null;
      const c = R.reduce((a, b) => (nd(hits[b]) > nd(hits[a]) || (nd(hits[b]) === nd(hits[a]) && ns(hits[b]) > ns(hits[a]))) ? b : a);
      return out('precursor', c, 'suspected', `Early warning: possible ${T.LABEL[c].toLowerCase()}`,
        'The sensor is still reporting valid data, but telemetry shows warning signs. Nothing has failed yet.', R.length > 1 ? R.flatMap(x => hits[x]) : hits[c],
        R.filter(x => x !== c), {level: 'Low', basis: 'Warning signs only; no reading has been lost.'});
    }
    if (dq) {
      const pev = [ev('readings', 'direct', facts.pattern || 'Readings are anomalous.')], strong = ['invalid', 'impossible', 'stuck'].includes(status);
      const cf = {level: strong ? 'High' : 'Moderate', basis: strong ? 'Deterministic check on the readings.' : 'Statistical check over recent readings.'};
      if (state === 'confirmed') return out('data_quality', cat, 'confirmed', `${T.LABEL[cat]} confirmed`, confirmText(hits[cat]) + ' The readings are anomalous in the way described below.', hits[cat].concat(pev), others, conf('confirmed', hits[cat]));
      const contrib = state === 'suspected' ? {category: cat, label: T.LABEL[cat], status: 'suspected', evidence: hits[cat], note: suspectText(hits[cat])} : null;
      const why = nRep && state === 'none' ? 'Device telemetry shows nothing abnormal, so the cause of the anomaly is not identified.'
        : !nRep ? 'No device telemetry is reported, so the cause of the anomaly is not identified.'
        : state !== 'suspected' ? 'The cause of the anomaly is not identified.' : `Telemetry hints at ${T.LABEL[cat].toLowerCase()}, but one weak signal is not enough to name it.`;
      return out('data_quality', 'data_quality', 'confirmed', 'Data Quality Anomaly confirmed', `The readings are confirmed anomalous. ${why}`, pev, [], cf, null, contrib);
    }
    if (state === 'confirmed') return out('availability', cat, 'confirmed', `${T.LABEL[cat]} confirmed`, confirmText(hits[cat]), hits[cat], others, conf('confirmed', hits[cat]));
    if (state === 'suspected') return out('availability', cat, 'suspected', `${T.LABEL[cat]} suspected`, suspectText(hits[cat]), hits[cat], others, conf('suspected', hits[cat]));
    const all = ROOT.flatMap(c => hits[c]), rl = ruled.filter(r => r.category === 'power' || r.category === 'network');
    const why = state === 'conflict' ? `The evidence points to more than one cause (${names(others, ', ')}), so none can be named.`
      : state === 'tie' ? `Equally weak evidence points to ${names(others, ' and ')}; the reported signals cannot separate them.`
      : !nRep ? 'No diagnostic telemetry (heartbeat, supply voltage, network status, self-test, device logs) is reported for this sensor, so power, network, hardware and firmware failures cannot be told apart. This does not mean any of them is fine.'
      : 'The signals that are reported do not point to a cause' + (rl.length ? `, and they rule out ${rl.map(r => T.LABEL[r.category].toLowerCase()).join(' and ')}.` : '.');
    return out('availability', 'unknown', 'unknown', 'Cause Unknown', why, all, state === 'conflict' || state === 'tie' ? others : [], null);
  }

  /* ---- Failure Lab scenarios (mirror of scenarios.py) ---- */
  const nominal = () => ({hb: {state: 'alive', resets: 0}, volt: 3.30, link: {gateway: 'up', mqtt: 'connected', rssi: -58}, selftest: {result: 'pass', code: null}, env: {temp_c: 41, limit_c: 70}, logs: [], simulated: true});
  function effects(cat, t) {
    let tele = nominal(), off = false, noise = 1, drift = 0;
    if (cat === 'power') {
      if (t <= 16) { tele.volt = 3.30 - .45 * t / 16; noise = 1 + t / 16 }
      else { off = true; tele.volt = Math.max(.4, 2.85 - .12 * (t - 16)); tele.hb = {state: 'lost', resets: 0}; if (tele.volt < V_MIN) tele.logs = ['BROWNOUT'] }
    } else if (cat === 'network') {
      if (t <= 10) tele.link.rssi = -62 - 2.8 * t; else { off = true; tele.link = {gateway: 'down', mqtt: 'disconnected', rssi: -92}; tele.hb = {state: 'lost', resets: 0} }
    } else if (cat === 'hardware') {
      if (t > 4) { off = true; tele.selftest = {result: 'fail', code: 'SENSOR_NOT_DETECTED'}; tele.logs = ['I2C_NACK'] }
    } else if (cat === 'environmental') {
      const temp = Math.min(86, 45 + 1.7 * t); tele.env.temp_c = temp; noise = 1 + 2.5 * Math.min(1, Math.max(0, (temp - 55) / 31)); if (temp > 70) tele.logs = ['TEMP_WARN'];
    } else if (cat === 'firmware') {
      if (t > 4) { off = true; tele.hb = {state: 'alive', resets: Math.floor((t - 4) / 3) + 1}; tele.logs = ['WDT_RESET'] }
    } else if (cat === 'data_quality') drift = -Math.min(5, .1 * t);
    else if (cat === 'unknown') { off = t > 2; tele = null }
    return {offline: off, noise, drift, tele};
  }
  const LIMITED = {power: t => ({volt: t.volt}), network: t => ({link: {rssi: t.link.rssi}}), hardware: t => ({selftest: t.selftest}),
    environmental: t => ({env: t.env}), firmware: t => ({logs: t.logs}), data_quality: t => t};
  function step(cat, t, cov = 'full') {
    const e = effects(cat, t); let tele = e.tele;
    if (tele == null || cov === 'none') tele = null; else if (cov === 'limited') tele = {...LIMITED[cat](tele), simulated: true};
    return {offline: e.offline, noise: e.noise, drift: e.drift, tele};
  }

  /* ---- reliability from valid observations only (mirror of reliability.py) ---- */
  const WINDOW = 60, MIN_VALID = 20;
  class Reliability {
    constructor(crosscheck = true) { this.crosscheck = crosscheck; this.w = [] }
    add(kind, agree) { this.w.push([kind, agree]); if (this.w.length > WINDOW) this.w.shift() }
    clear() { this.w = [] }
    summary(stability = null, state = 'active') {
      const n = this.w.length, val = this.w.filter(x => x[0] === 'valid').map(x => x[1]), rej = this.w.filter(x => x[0] === 'rejected').length, mis = this.w.filter(x => x[0] === 'missing').length, nv = val.length;
      const agreement = nv && this.crosscheck ? val.reduce((a, b) => a + b, 0) / nv : null, validity = nv + rej ? nv / (nv + rej) : null, avail = n ? nv / n : null;
      const factors = [
        {name: 'Agreement with other sensors', value: agreement, used: agreement != null, note: this.crosscheck ? 'How well its valid readings match what the other sensors predict.' : 'Not used: no other sensor carries information about this one, so agreement would mean nothing.'},
        {name: 'Valid readings', value: validity, used: validity != null, note: `${nv} usable of ${nv + rej} readings that arrived; ${rej} rejected as invalid, impossible or stuck.`},
        {name: 'Stability', value: stability, used: stability != null, note: stability != null ? 'Its own scatter compared with its normal spread.' : 'Needs 20 consecutive valid readings.'},
        {name: 'Availability', value: avail, used: false, note: `${mis} missing of the last ${n} ticks. Shown for information; missing readings do not lower reliability.`}];
      const usable = nv >= MIN_VALID && (agreement != null || stability != null);
      let value = null; if (usable && state !== 'unavailable') { value = 1; factors.filter(f => f.used).forEach(f => value *= f.value) }
      let status, reason = null;
      if (value != null) status = 'ok';
      else if (state === 'unavailable') { status = 'unavailable'; reason = 'Not measurable while the sensor is not delivering valid readings.' }
      else if (nv < MIN_VALID) { status = 'insufficient'; reason = `Insufficient Data: ${nv} of ${MIN_VALID} valid readings collected.` }
      else { status = 'insufficient'; reason = 'Insufficient Data: this sensor cannot be cross-checked and its noise self-check has no full window yet.' }
      return {value, status, reason, n_valid: nv, n_rejected: rej, n_missing: mis, window: n, min_valid: MIN_VALID, factors};
    }
  }
  return {T, collect, pick, diagnose, nominal, effects, step, Reliability, CATS: T.CATS, TITLE: T.TITLE, DESC: T.DESC, LABEL: T.LABEL, SCOPE: T.SCOPE, ACTIONS: T.ACTIONS};
})();
if (typeof module !== 'undefined') module.exports = SFD;
