'use strict';

const simple = new Set(['help', 'login', 'session', 'probe', 'queue', 'sync', 'reconnect', 'close']);
const usage = 'login | session | probe | queue | history [DAYS] | status JOB | logs JOB [LINES] | gpu-report JOB | sync | submit TASK [PARTITION] | exec [--timeout SECONDS] COMMAND|--stdin | reconnect | close';

function execAction(script, seconds) {
  if (typeof script !== 'string' || !script.trim() || script.includes('\0') || Buffer.byteLength(script) > 32768)
    throw new Error('exec needs a nonempty UTF-8 Bash command (up to 32 KiB, no NUL).');
  if (!Number.isInteger(seconds) || seconds < 1 || seconds > 86400)
    throw new Error('exec timeout must be 1–86400 seconds.');
  return {op:'exec', script:script.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n'), seconds};
}

function numberArg(value, defaultValue, maximum, name) {
  if (value === undefined) return defaultValue;
  if (typeof value !== 'string' || !/^[1-9]\d*$/.test(value) || Number(value) > maximum) {
    throw new Error(name + ' must be between 1 and ' + maximum + '.');
  }
  return Number(value);
}

function parseAction(argv, readStdin) {
  const [op='help', ...args] = argv;
  if (op === 'exec') {
    let seconds = 120;
    if (args[0] === '--timeout') {
      args.shift();
      seconds = numberArg(args.shift(), undefined, 86400, 'Timeout');
    }
    if (args.length !== 1) throw new Error('Pass one quoted Bash command or use exec --stdin.');
    const script = args[0] === '--stdin' ? readStdin?.() : args[0];
    return execAction(script, seconds);
  }
  if (simple.has(op) && args.length === 0) return {op};
  if (op === 'history' && args.length <= 1) {
    return {op, days: numberArg(args[0],14,90,'Days')};
  }
  if (['status','logs','gpu-report'].includes(op)) {
    const [id, limit] = args;
    if (typeof id !== 'string' || !/^[1-9]\d{0,17}$/.test(id)) throw new Error('A numeric Slurm job ID is required.');
    if (op !== 'logs' && args.length === 1) return {op,id};
    if (op === 'logs' && args.length <= 2) return {op,id,lines:numberArg(limit,50,200,'Lines')};
  }
  if (op === 'submit' && [1,2].includes(args.length)) {
    const [task,partition] = args;
    // The remote, version-controlled launcher decides which tasks actually exist.
    if (typeof task !== 'string' || !/^[a-z][a-z0-9-]{0,47}$/.test(task)) throw new Error('Invalid task name.');
    if (partition !== undefined && (typeof partition !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$/.test(partition))) {
      throw new Error('Invalid partition.');
    }
    return {op,task,partition};
  }
  throw new Error('Invalid command or arguments. Usage: ' + usage);
}

function validated(request) {
  if (!request || typeof request !== 'object' || typeof request.op !== 'string') throw new Error('Invalid request.');
  if (request.op === 'exec') {
    if (Object.keys(request).some(key => !['op','script','seconds'].includes(key))) throw new Error('Unexpected request field.');
    return execAction(request.script, request.seconds);
  }
  const fields = {
    history: ['days'], status: ['id'], logs: ['id','lines'], 'gpu-report': ['id'], submit: ['task','partition'],
  }[request.op] || [];
  if (Object.keys(request).some(key => key!=='op' && !fields.includes(key))) throw new Error('Unexpected request field.');
  const args = fields.filter(key => request[key] !== undefined).map(key => String(request[key]));
  return parseAction([request.op,...args]);
}

module.exports = {parseAction,validated,usage};
