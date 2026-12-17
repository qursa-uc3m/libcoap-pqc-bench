"""Small-sample local preview. One private loopback and broker per worker."""
import os, sys, json, time, signal, random, itertools, subprocess as sp
from pathlib import Path
import runner as b

root=Path(sys.argv[1])
index,workers=map(int,sys.argv[2:4])
profiles=sys.argv[4].split(',')
env=os.environ
certs=env['SIGNATURES'].split(',')
groups=(env['ALL_GROUPS']+','+env['EXPERIMENTAL_GROUPS']).split(',')
assert len(groups)==20 and len(certs)==8
n=2
kemhash=b.digest(b.ROOT/'.deps/local/lib/libwolfssl.so')
choices=[]
for rep in range(8):
 for stack,role,(group,cert),retry in itertools.product(('paho','wolfmqtt'),('pub','sub'),[('ML_KEM_768','ML_DSA_65'),('X25519','EC_P256'),('HQC_3','ML_DSA_65')],('0','2000')):
    choices.append((stack,role,'pki',group,cert,retry))
random.Random(342).shuffle(choices)
def batch(task,port,work):
    client,case,mode,g,c,retry=task
    env['BENCH_MQTTSN_RETRY_MS']=retry
    proto='coap' if client=='libcoap' else 'mqttsn'
    backend='oqs-experimental' if g in b.EXPERIMENTAL_KEMS else 'native'
    env.update(COAP_PORT=str(port), COAPS_PORT=str(port), MQTTSN_GATEWAY_PORT=str(port),
               BENCH_MQTTSN_CLIENT=client, BENCH_DATA_DIR=str(work), BENCH_DEADLINE='8')
    sys.argv=['runner.py',proto,'client','-n',str(n),'-sec-mode',mode,'-parallelization','background','-backend',backend]
    if c: sys.argv+=['-cert-config',c]
    if proto=='coap':
        sys.argv+=['-r','async?1' if case=='B' else 'time','-confirm','non' if case=='C' else 'con']
    else:
        sys.argv+=['-role',case]
    a=b.options()
    env.pop('MQTT_WOLFSSL_GROUPS',None)
    env.pop('COAP_WOLFSSL_GROUPS',None)
    if a.coap and backend=='oqs-experimental':
        env['COAP_WOLFSSL_GROUPS']=':'.join(b.EXPERIMENTAL_KEMS)
    command=b.server_command(a,work)
    for i in range(n):
        (work/'clients'/str(i)).mkdir(parents=True)
    with (work/'server.log').open('w') as log:
        proc=sp.Popen(command, cwd=work,stdout=log,stderr=log,stdin=sp.DEVNULL,start_new_session=True)
        try:
            limit=time.monotonic()+3
            while f':{port:04X} ' not in Path('/proc/net/udp').read_text():
                if proc.poll() is not None or time.monotonic()>limit:
                    raise RuntimeError('server did not bind')
                time.sleep(.003)
            if not a.coap: time.sleep(.025)
            env['COAP_WOLFSSL_GROUPS']=env['MQTT_WOLFSSL_GROUPS']=g
            start=time.time()
            try:
                b.clients(a,work)
            except RuntimeError as err:
                (work/'error.txt').write_text(str(err))
            stop=time.time()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(.06)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    rows=[]
    completed=[]
    for i in range(n):
        folder=work/'clients'/str(i)
        try:
            r=b.client_result(folder,mode!='nosec',1)
            if r['success']:
                text=(folder/'client.log').read_text(errors='replace')
                r['negotiated']=b.verify(a,work,g,text,per_client=True)
                completed.append(text)
        except Exception as exc:
            r=dict(client=i,success=False,error=str(exc))
        rows.append(r)
    if completed:
        a.n=len(completed)
        b.verify(a,work,g,'\n'.join(completed))
    return dict(retry_ms=int(retry),server_port=port,start=start,stop=stop,stack=client,scenario=case,mode=mode,group=g,cert=c,
                backend=backend,clients=rows,resource=a.r if a.coap else a.role,
                wolfssl_sha256=kemhash,binary_sha256=b.digest(Path(command[0])),
                client_sha256=b.digest(Path(b.client_command(a)[0])))
for profile in profiles:
    folder=root/profile
    folder.mkdir()
    if profile not in ('fiducial','smoke'):
        params=sp.check_output([sys.executable,'network_emulation/profiles.py',profile],text=True).split()
        sp.run(['tc','qdisc','replace','dev','lo','root','netem',*params],check=True)
    before=sp.check_output(['tc','qdisc','show','dev','lo'],text=True)
    (folder/'network.txt').write_text(before)
    print(profile,before.strip())
    log=folder/'capture.log'
    with log.open('w') as out:
        cap=sp.Popen(['dumpcap','-i','lo','-f','udp portrange 20000-24599 and host 127.0.0.1','-w',folder/'traffic.pcapng'], stderr=out,start_new_session=True)
        try:
            start=time.monotonic()
            while 'File:' not in log.read_text():
                if cap.poll() is not None or time.monotonic()-start>10: raise RuntimeError('capture')
                time.sleep(.05)
            for k,task in enumerate(choices):
                if k%workers!=index: continue
                if env.get("PREVIEW_ONLY") and str(k) not in env["PREVIEW_ONLY"].split(","): continue
                work=folder/str(k)
                work.mkdir()
                try:
                    record=batch(task,20000+k*2,work)
                except Exception as err:
                    record=dict(error=str(err),task=task,clients=[])
                (work/'outcome.json').write_text(json.dumps(record))
                print(profile,k,*task,sum(r['success'] for r in record['clients']),record.get('error',''),round(time.monotonic()-start,1))
            time.sleep(.45)
        finally:
            b.stop(cap,signal.SIGINT,10)
    assert cap.returncode==0
    assert before==sp.check_output(['tc','qdisc','show','dev','lo'],text=True)
    (folder/'done').touch()
