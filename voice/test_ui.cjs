const assert=require('assert'),vm=require('vm'),fs=require('fs')
let els={},sent=[],now=0,played=0,stopped=0
function node(){return {connect(){},append(){},replaceChildren(){},disconnect(){}}}
let env={window:{},document:{querySelector:k=>els[k]??=node(),createElement:node},performance:{now:()=>now},navigator:{mediaDevices:{getUserMedia:async()=>({getTracks:()=>[]})}},Audio:class{pause(){} play(){played++;return Promise.resolve()}},WebSocket:class{readyState=1;send(msg){if(typeof msg==='string')sent.push(JSON.parse(msg))}},AudioContext:class{currentTime=0;sampleRate=48000;createGain(){return {connect(){},gain:{setTargetAtTime(){}}}}resume(){} createScriptProcessor(){return node()}createMediaStreamSource(){return node()}}}
vm.createContext(env)
let run=s=>vm.runInContext(s,env)
run(fs.readFileSync('soft.html','utf8').split('<script>')[1].split('</script>')[0])
let frames=(n,v)=>{for(let i=0;i<n;i++){now+=21.333;run('proc.onaudioprocess({inputBuffer:{getChannelData:()=>new Float32Array(1024).fill('+v+')}})')}}
;(async()=>{
 await run("$('#start').onclick()")
 run('sources.push({stop(){}})')
 frames(8,.1);frames(10,0)
 assert(sent.at(-1).probe)
 run("ws.onmessage({data:JSON.stringify({id,probed:'ah'})})")
 assert.equal(run('sources.length'),1)
 frames(6,.1);run("partial='stop'");frames(1,.1);assert.equal(run('sources.length'),0)
 frames(20,0);assert(!run('active'))
 frames(160,.1);run("forecast=[0,.7];partial='and';confidence=.2;$('#bc').checked=true");frames(10,0)
 assert.equal(played,1);assert(run('active'));frames(25,0);assert(!run('active'))
 console.log('PASS short ack, stop, one acknowledgment, extended pause and commit')
})().catch(e=>{console.error(e);process.exit(1)})
