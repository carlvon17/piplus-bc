window.jointsTrace = [];
window.Worker = class extends Worker {
 constructor(...args) {
   super(...args);
   this.addEventListener("message", e => {
     const r=e.data?.result;
     if (!r?.data?.qpos || !Number.isFinite(r.simTimeEnd)) return;
     const log=window.jointsTrace;
     if (log.length && r.simTimeEnd<=log[log.length-1][0]) log.length=0;
     log.push([r.simTimeEnd, ...r.data.qpos]);
   });
 }
};
