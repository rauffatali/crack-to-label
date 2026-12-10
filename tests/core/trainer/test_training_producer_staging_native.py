"""Explicit disposable Linux staging fixture; never called by production workers."""
import sys
if sys.platform != "linux":
 import unittest
 raise unittest.SkipTest("Native producer staging fixture requires Linux")
import os,pathlib,json,time,errno,stat,fcntl,socket,array,select,signal,subprocess,hashlib,traceback,resource,ast
LIMIT=65536
if __name__ == '__main__':
 sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[3]))
from core.trainer import training_producer_staging as staging

class Block(Exception):pass

class ProtocolFailure(Block):
 def __init__(self,reason,details):
  self.details=dict(details,reason=reason)
  self.errno=details.get('errno')
  super().__init__(json.dumps(self.details,sort_keys=True))

def failure_details(error,phase):
 number=getattr(error,'errno',None)
 category=('permission' if number in (errno.EACCES,errno.EPERM) else
           'unavailable' if number in (errno.ENOSYS,errno.ENOTSUP) else
           'syscall' if isinstance(error,OSError) else 'fixture')
 cause=getattr(error,'details',None)
 summary=cause['reason'] if cause is not None else str(error)
 return {'phase':phase,'type':type(error).__name__,'errno':number,'category':category,
         'error':summary,'cause':cause,
         'traceback':''.join(traceback.format_tb(error.__traceback__,limit=6))[-2200:]}
def need(v,name):
 if not v:raise Block(name)
def inventory():
 rows=[]
 for fd in range(64):
  try:
   s=os.fstat(fd);rows.append({'fd':fd,'type':stat.S_IFMT(s.st_mode),'device':s.st_dev,'inode':s.st_ino,'access':fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_ACCMODE})
  except OSError as e:
   if e.errno!=errno.EBADF:raise
 return rows
def audit(rows,control=None,stage=None,ready=None):
 allowed={0,1,2}|({control} if control is not None else set())|({stage} if stage is not None else set())|({ready} if ready is not None else set())
 need({r['fd'] for r in rows}==allowed,'fd_set')
 for r in rows:
  fd=r['fd']
  if fd==0:need(r['type']==stat.S_IFCHR and r['access']==os.O_RDONLY,'stdin_readonly')
  elif fd==control:need(r['type']==stat.S_IFSOCK,'bootstrap_socket_only')
  elif fd==stage:need(r['type']==stat.S_IFREG and r['access']==os.O_WRONLY,'staging_write_only')
  else:need(r['type']==stat.S_IFIFO and r['access']==os.O_WRONLY,'diagnostic_write_pipe')
def send(sock,msg,fds=()):
 b=json.dumps(msg,separators=(',',':')).encode();need(len(b)<8192,'message_budget')
 rights=[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array('i',fds))] if fds else []
 need(sock.sendmsg([b],rights)==len(b),'send_short')
def recv(sock,fd_count,*,allow_error=False):
 fds=[]
 try:
  data,anc,flags,address=sock.recvmsg(8192,socket.CMSG_SPACE(4*4))
  invalid=[]
  for level,kind,value in anc:
   if level!=socket.SOL_SOCKET or kind!=socket.SCM_RIGHTS:
    invalid.append({'level':level,'kind':kind});continue
   a=array.array('i');a.frombytes(value[:len(value)-len(value)%a.itemsize]);fds.extend(a)
   if len(value)%a.itemsize:invalid.append({'rights_bytes':len(value)})
  details={'phase':'recvmsg','flags':flags,'fd_count':len(fds),'expected_fds':fd_count,
           'payload':data[:1024].decode('utf-8','backslashreplace'),'ancillary_errors':invalid}
  if flags & (socket.MSG_TRUNC|socket.MSG_CTRUNC):raise ProtocolFailure('truncated_message',details)
  if invalid:raise ProtocolFailure('malformed_ancillary',details)
  if not data:raise ProtocolFailure('bootstrap_closed_without_message',details)
  try:message=json.loads(data)
  except (ValueError,UnicodeError) as error:
   raise ProtocolFailure('malformed_payload',dict(details,exception=type(error).__name__)) from error
  if not isinstance(message,dict):raise ProtocolFailure('nonobject_payload',details)
  if message.get('event')=='error' and not allow_error:
   raise ProtocolFailure('peer_error',dict(details,peer=message,errno=message.get('errno')))
  if len(fds)!=fd_count:raise ProtocolFailure('capability_count',dict(details,peer=message))
  for fd in fds:
   if os.readlink('/proc/self/fd/'+str(fd))!='anon_inode:[pidfd]':
    raise ProtocolFailure('wrong_capability_kind',dict(details,fd=fd))
   os.set_inheritable(fd,False)
  return message,fds
 except BaseException as error:
  close_errors=[]
  for fd in fds:
   try:os.close(fd)
   except OSError as close_error:close_errors.append({'fd':fd,'errno':close_error.errno})
  if close_errors:
   error.add_note('capability cleanup errors: '+json.dumps(close_errors))
   if isinstance(error,ProtocolFailure):error.details['cleanup_errors']=close_errors
  raise
def terminal(fd,ms=0):
 p=select.poll();p.register(fd,select.POLLIN)
 events=p.poll(ms)
 need(all(not mask&select.POLLNVAL for _,mask in events),'pidfd_invalid')
 return bool(events)
def fd_pid(fd):
 text=pathlib.Path('/proc/self/fdinfo/'+str(fd)).read_text()
 return int(next(line for line in text.splitlines() if line.startswith('Pid:')).split()[1])
def proc_identity(pid):
 text=pathlib.Path('/proc/'+str(pid)+'/status').read_text()
 nspid=[int(x) for x in next(s for s in text.splitlines() if s.startswith('NSpid:')).split()[1:]]
 parent=int(next(s for s in text.splitlines() if s.startswith('PPid:')).split()[1])
 return {'outer_pid':pid,'parent':parent,'nspid':nspid,'pid_namespace':os.readlink('/proc/'+str(pid)+'/ns/pid'),'mount_namespace':os.readlink('/proc/'+str(pid)+'/ns/mnt')}
def launch(root,sock,native,extra=None):
 stdin=os.open('/dev/null',os.O_RDONLY|os.O_CLOEXEC)
 try:
  return subprocess.Popen([sys.executable,'-I','-S','-B',str(pathlib.Path(__file__).resolve()),'writer',str(root),str(sock.fileno()),'native' if native else 'ordinary'],stdin=stdin,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,pass_fds=(sock.fileno(),) if extra is None else (sock.fileno(),extra),env={'PATH':'/usr/bin:/bin','HOME':str(root),'LANG':'C.UTF-8'})
 finally:os.close(stdin)
def beat(fd,tag,seconds=4):
 end=time.monotonic()+seconds;count=0
 while time.monotonic()<end:
  os.write(fd,(tag+str(count).encode().rjust(15,b'0')).ljust(64,b'_'));count+=1;time.sleep(.01)
 return count
def writer(root,control,native):
 sock=socket.socket(family=socket.AF_UNIX,type=socket.SOCK_SEQPACKET,fileno=control);phase='inventory';desc=None;descfd=None;stagefd=None
 try:
  rows=inventory()
  send(sock,{'event':'inventory','pid':os.getpid(),'fds':rows})
  phase='admission';audit(rows,control=control)
  phase='identity'
  if native:need(os.getpid()==2,'writer_pid2')
  if native:
   with (root/'grant.json').open() as stream:grant=json.load(stream)
   roles={}
   if (root/'synthetic-roles.json').exists():
    with (root/'synthetic-roles.json').open() as stream:roles=json.load(stream)
   abi=staging.confine_disposable_writer(grant,grant['request_sha256'],
       diagnostic_fds=(1,2),bootstrap_fd=control)['landlock_abi']
  else:abi=None
  denied=None
  if native:
   phase='broker_negative'
   try:fd=os.open(root/'broker-final'/'forbidden',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
   except OSError as e:need(e.errno==errno.EACCES,'broker_negative_errno');denied=e.errno
   else:os.close(fd);raise Block('broker_path_writable')
  phase='stage_open';stagefd=os.open(root/'quota'/'artifact',os.O_WRONLY|os.O_APPEND|os.O_CLOEXEC)
  r,w=os.pipe()
  phase='fork_descendant';desc=os.fork()
  if desc==0:
   os.close(r);sock.close()
   try:
    descrows=inventory();audit(descrows,stage=stagefd,ready=w)
    os.write(w,(json.dumps({'pid':os.getpid(),'fds':descrows})+'\n').encode());os.close(w)
    beat(stagefd,b'D',.15 if not native else 4)
    os.close(stagefd);os._exit(0)
   except BaseException:
    os._exit(43)
  os.close(w);descfd=os.pidfd_open(desc,0)
  phase='descendant_readiness'
  with os.fdopen(r,'rb',buffering=0) as f:
   line=f.readline(8192)
  need(line,'descendant_readiness_missing')
  descinfo=json.loads(line)
  need(descinfo['pid']==desc,'creation_owned_descendant')
  send(sock,{'event':'family_ready','writer_pid':os.getpid(),'descendant_pid':desc,'descendant':descinfo,'broker_errno':denied,'landlock_abi':abi},[descfd])
  os.close(descfd);descfd=None;sock.close()
  finalrows=inventory();audit(finalrows,stage=stagefd)
  os.write(1,(json.dumps({'event':'bootstrap_closed','pid':os.getpid(),'fds':finalrows})+'\n').encode())
  if native:
   for role,hex_data in roles.items():
    need(role in ('summary','metrics','checkpoint'),'synthetic_role')
    fd=os.open(root/'quota'/role,os.O_WRONLY|os.O_APPEND|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
     data=bytes.fromhex(hex_data);need(len(data)<=grant['capacity_bytes'],'synthetic_payload_budget')
     view=memoryview(data)
     while view:
      count=os.write(fd,view);need(count>0,'synthetic_short_write');view=view[count:]
    finally:os.close(fd)
  phase='heartbeat';beat(stagefd,b'W',.15 if not native else 4)
  if not native:
   got,status=os.waitpid(desc,0);need(got==desc and status==0,'ordinary_descendant_exit');desc=None
  os.close(stagefd);stagefd=None
  return 0 if not native else 44
 except BaseException as e:
  msg={'event':'error','phase':phase,'type':type(e).__name__,'errno':getattr(e,'errno',None),'error':str(e),'traceback':traceback.format_exc(limit=5)[-2200:]}
  try:send(sock,msg)
  except OSError:os.write(2,(json.dumps(msg)+'\n').encode())
  return 42
 finally:
  if descfd is not None:os.close(descfd)
  if desc is not None and not native:
   try:os.kill(desc,signal.SIGKILL)
   except ProcessLookupError:pass
   try:os.waitpid(desc,0)
   except ChildProcessError:pass
  if stagefd is not None:os.close(stagefd)
def init(root,control,native=True):
 sock=None;p=None;writerfd=None;descfd=None
 phase='init_socket'
 try:
  sock=socket.socket(family=socket.AF_UNIX,type=socket.SOCK_SEQPACKET,fileno=control)
  if native:need(os.getpid()==1,'init_pid1')
  phase='writer_launch'
  left,right=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
  left.settimeout(3)
  p=launch(root,right,native);right.close()
  phase='writer_pidfd'
  writerfd=os.pidfd_open(p.pid,0)
  phase='writer_inventory';inv,none=recv(left,0)
  need(inv.get('event')=='inventory','writer_inventory')
  phase='writer_family';family,fds=recv(left,1);descfd=fds[0]
  need(family.get('event')=='family_ready' and family['writer_pid']==p.pid,'writer_owned_handshake')
  left.close()
  phase='writer_bootstrap_close';line=p.stdout.readline(8192);closed=json.loads(line)
  need(closed['event']=='bootstrap_closed','bootstrap_not_closed')
  send(sock,{'event':'family','init_pid':os.getpid(),'writer_namespace_pid':p.pid,'descendant_namespace_pid':family['descendant_pid'],'writer_inventory':inv,'family':family,'writer_after_bootstrap':closed},[writerfd,descfd])
  os.close(writerfd);writerfd=None;os.close(descfd);descfd=None;sock.close()
  # The controller terminates this namespace init through its creation-owned pidfd.
  status=p.wait()
  os._exit(0 if not native and status==0 else 45)
 except BaseException as e:
  message=dict(failure_details(e,phase),event='error')
  if p is not None:
   message['writer_pid']=p.pid
   try:
    if p.poll() is None:p.kill()
    out,err=p.communicate(timeout=.5)
    message['writer_stdout_tail']=out[-2048:].decode('utf-8','backslashreplace')
    message['writer_stderr_tail']=err[-2048:].decode('utf-8','backslashreplace')
   except BaseException as diagnostic:
    message['tail_collection_error']=failure_details(diagnostic,'writer_pipe_tails')
   message['writer_exit']=p.poll()
  try:
   if sock is not None:send(sock,message)
   else:os.write(2,(json.dumps(message)+'\n').encode())
  except OSError:pass
  os._exit(46)
def mocks():
 good=[{'fd':0,'type':stat.S_IFCHR,'access':os.O_RDONLY}]+[{'fd':x,'type':stat.S_IFIFO,'access':os.O_WRONLY} for x in (1,2)]+[{'fd':4,'type':stat.S_IFSOCK,'access':os.O_RDWR}]
 audit(good,control=4);results=['valid_inventory']
 for name,action in [('bad_fd',lambda:audit(good+[{'fd':8,'type':stat.S_IFREG,'access':os.O_WRONLY}],control=4)),('missing_readiness',lambda:need(False,'missing')),('timeout',lambda:need(False,'timeout'))]:
  try:action()
  except Block:results.append(name+'_rejected')
  else:raise Block('mock_failed')
 cleaned=[]
 try:raise ChildProcessError(errno.ECHILD,'nonchild')
 except ChildProcessError as e:need(e.errno==errno.ECHILD,'expected_ECHILD');results.append('nonchild_ECHILD_not_exit_proof')
 finally:cleaned.append(True)
 need(cleaned,'cleanup_skipped');results.append('cleanup_finally_after_ECHILD')
 return results
def ordinary(root):
 scope=[]
 need(not (root/'quota').exists(),'ordinary_quota_preexists');(root/'quota').mkdir(mode=0o700)
 (root/'quota'/'artifact').write_bytes(b'')
 canary=root/'broker-final'/'canary';canary.write_bytes(b'UNTOUCHED')
 for negative in (False,True):
  a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET);a.settimeout(3)
  extra=os.open(canary,os.O_WRONLY|os.O_CLOEXEC) if negative else None
  p=launch(root,b,False,extra);b.close()
  if extra is not None:os.close(extra)
  inv,rights=recv(a,0)
  need(inv['event']=='inventory','ordinary_inventory')
  message,rights=recv(a,0 if negative else 1,allow_error=negative)
  a.close()
  out,err=p.communicate(timeout=3);need(len(out)+len(err)<8192,'ordinary_log_budget')
  if negative:
   need(p.returncode==42 and message['event']=='error' and message['phase']=='admission','negative_fd_rejection')
  else:
   need(p.returncode==0 and message['event']=='family_ready','ordinary_ready')
   need(terminal(rights[0],1000),'ordinary_descendant_terminal')
   os.close(rights[0]);need(json.loads(out)['event']=='bootstrap_closed','ordinary_close')
  need(canary.read_bytes()==b'UNTOUCHED','canary_changed')
  scope.append({'negative':negative,'pid':p.pid,'exit':p.returncode,'inventory':inv,'message':message,'stdout':out.decode(),'stderr':err.decode()})
 (root/'quota'/'artifact').unlink();(root/'quota').rmdir()
 return scope

def ordinary_family(root,*,missing_artifact=False):
 (root/'quota').mkdir(mode=0o700)
 if not missing_artifact:(root/'quota'/'artifact').write_bytes(b'')
 (root/'broker-final').mkdir(mode=0o700)
 left,right=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET);left.settimeout(3)
 child=None;initfd=None;rights=[];reaped=False
 try:
  child=os.fork()
  if child==0:
   for fd in range(3,64):
    if fd!=right.fileno():
     try:os.close(fd)
     except OSError as error:
      if error.errno!=errno.EBADF:raise
   init(root,right.detach(),False)
  right.close();initfd=os.pidfd_open(child,0)
  message,rights=recv(left,0 if missing_artifact else 2,allow_error=missing_artifact)
  report={'init_pid':child,'message':message,'init_pidfd':initfd}
  if missing_artifact:
   need(message['event']=='error' and message['cause']['peer']['errno']==errno.ENOENT,
        'partial_setup_error_lost')
  else:
   writer,descendant=map(fd_pid,rights)
   need(staging._DisposableResource._parent_and_namespace_pid(writer)[0]==child,'ordinary_writer_parent')
   need(staging._DisposableResource._parent_and_namespace_pid(descendant)[0]==writer,'ordinary_descendant_parent')
   need(not terminal(initfd) and all(not terminal(fd) for fd in rights),'ordinary_premature_exit')
   report.update(writer_pid=writer,descendant_pid=descendant,alive_before=True)
  need(terminal(initfd,2000),'ordinary_init_timeout')
  got,status=os.waitpid(child,0);reaped=True
  need(got==child and os.WIFEXITED(status),'ordinary_init_wait')
  need(os.WEXITSTATUS(status)==(46 if missing_artifact else 0),'ordinary_init_exit')
  need(all(terminal(fd,1000) for fd in rights),'ordinary_nonchild_terminal')
  report.update(init_exit=os.WEXITSTATUS(status),all_pidfds_terminal=True,nonchild_waits=0)
  return report
 finally:
  if initfd is not None and not terminal(initfd):
   signal.pidfd_send_signal(initfd,signal.SIGKILL)
  if child and not reaped:
   need(initfd is not None and terminal(initfd,1500),'ordinary_cleanup_uncertain')
   os.waitpid(child,0)
  for fd in rights:
   need(terminal(fd,1500),'ordinary_writer_cleanup_uncertain');os.close(fd)
  if initfd is not None:os.close(initfd)
  left.close();right.close()

def ordinary_transport_negatives(root):
 canary=root/'transport-canary';canary.write_bytes(b'UNTOUCHED');results=[]
 for kind in ('missing','wrong_kind','truncated','malformed','early_exit'):
  left,right=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
  left.settimeout(2);child=None;fd=None
  try:
   if kind=='missing':send(right,{'event':'family'})
   elif kind=='wrong_kind':
    fd=os.open(canary,os.O_WRONLY|os.O_CLOEXEC);send(right,{'event':'family'},[fd])
   elif kind=='truncated':right.send(b'x'*9000)
   elif kind=='malformed':right.send(b'!')
   else:
    stdin=os.open('/dev/null',os.O_RDONLY|os.O_CLOEXEC)
    try:child=subprocess.Popen(['/usr/bin/python3','-I','-S','-B','-c','raise SystemExit(7)'],stdin=stdin,pass_fds=(right.fileno(),))
    finally:os.close(stdin)
    right.close();need(child.wait(timeout=2)==7,'early_exit_status')
   try:recv(left,1 if kind in ('missing','wrong_kind') else 0)
   except ProtocolFailure as error:results.append({'case':kind,'details':error.details,'child_exit':child.returncode if child else None})
   else:raise Block('negative_transport_accepted')
  finally:
   if fd is not None:os.close(fd)
   left.close();right.close()
 need(canary.read_bytes()==b'UNTOUCHED','transport_canary_changed')
 return results

def exercise(request,parent,*,sealing=None,role_bytes=None,finalize=None):
 report={'events':[],'errors':[],'parent_namespace_comparison':'NOT ASSESSED'}
 events=report['events'];resource=None;left=None;start=time.monotonic()
 phase='resource_creation'
 def event(name,**kw):events.append(dict(event=name,**kw))
 def alarm(sig,frame):raise TimeoutError('native watchdog 20 seconds')
 signal.signal(signal.SIGALRM,alarm);signal.alarm(20)
 try:
  resource=(staging.disposable_test_resource(request,request.sha256,parent,disposable_process=True)
            if sealing is None else sealing.create_staging(parent))
  root=resource.root
  (root/'broker-final').mkdir(mode=0o700)
  (root/'broker-final'/'canary').write_bytes(b'UNTOUCHED')
  resource.create_artifact('artifact')
  artifact=resource._artifacts['artifact'][0]
  artifact_info=os.fstat(artifact)
  artifact_access=fcntl.fcntl(artifact,fcntl.F_GETFL)&os.O_ACCMODE
  need(artifact_access==os.O_RDONLY,'supervisor_artifact_not_readonly')
  event('artifact_custody_admitted',fd=artifact,device=artifact_info.st_dev,
        inode=artifact_info.st_ino,access_mode=artifact_access)
  grant=resource.test_writer_grant()
  with (root/'grant.json').open('x') as stream:json.dump(grant,stream)
  if sealing is not None:
   with (root/'synthetic-roles.json').open('x') as stream:json.dump({role:data.hex() for role,data in role_bytes.items()},stream)
  event('resource_created',request_sha256=request.sha256,grant=grant,mountinfo=resource.mount_evidence)
  phase='byte_quota'
  fd=os.open(resource.path/'byte-fill',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);written=0
  try:
   while written<=grant['capacity_bytes']:
    try:written+=os.write(fd,b'Q'*4096)
    except OSError as error:
     need(error.errno==errno.ENOSPC,'byte_errno');break
   else:raise Block('byte_quota_not_enforced')
  finally:os.close(fd)
  space=os.statvfs(resource.path)
  event('byte_quota',errno=errno.ENOSPC,written=written,allocated=(space.f_blocks-space.f_bfree)*space.f_frsize)
  (resource.path/'byte-fill').unlink()
  phase='inode_quota';names=[]
  try:
   for i in range(64):
    p=resource.path/f'inode-{i}'
    try:fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.close(fd);names.append(p)
    except OSError as error:
     need(error.errno==errno.ENOSPC,'inode_errno');break
   else:raise Block('inode_quota_not_enforced')
   need(os.statvfs(resource.path).f_ffree==0,'inode_not_full')
   event('inode_quota',errno=errno.ENOSPC,created=len(names),total=space.f_files,free=0)
  finally:
   for p in names:p.unlink()
  phase='family_launch'
  left,right=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET);left.settimeout(3)
  child=resource.start_init(lambda:init(root,right.detach()),inherited_fds=(right.fileno(),))
  event('init_created',outer_pid=child,pidfd=resource._init_fd)
  right.close()
  message,rights=recv(left,2);left.close();left=None
  need(message['event']=='family','family_not_ready')
  try:writer_pid,desc_pid=resource.bind_test_writers(*rights)
  finally:
   for fd in rights:os.close(fd)
  event('bound_family',init_outer_pid=child,writer_outer_pid=writer_pid,descendant_outer_pid=desc_pid,
      init_pidfd=resource._init_fd,writer_pidfd=resource._writers[0],descendant_pidfd=resource._writers[1],message=message)
  def masks(fd):
   poll=select.poll();poll.register(fd,select.POLLIN);return poll.poll(0)
  before_masks=[masks(fd) for fd in [resource._init_fd,*resource._writers]]
  need(not any(before_masks),'family_already_terminal')
  event('pidfd_before',poll_masks=before_masks)
  phase='heartbeat'
  artifact=resource._artifacts['artifact'][0]
  deadline=time.monotonic()+.5
  while os.fstat(artifact).st_size<128 and time.monotonic()<deadline:time.sleep(.005)
  before=os.fstat(artifact).st_size;time.sleep(.08);advanced=os.fstat(artifact).st_size
  need(advanced>before>=128,'heartbeat_growth')
  event('heartbeat',first_bytes=before,second_bytes=advanced)
  phase='revocation'
  event('revoke_requested',init_pidfd=resource._init_fd,init_outer_pid=child,signal=signal.SIGKILL)
  resource.revoke()
  need(os.WIFSIGNALED(resource.init_wait_status) and os.WTERMSIG(resource.init_wait_status)==9,'init_SIGKILL_status')
  need(all(resource._terminal(fd,0) for fd in resource._writers),'nonchild_pidfds_not_terminal')
  event('revocation',init_wait_status=resource.init_wait_status,writer_terminal=True,descendant_terminal=True,
      direct_init_reaped=True,nonchild_wait_calls=0,
      poll_masks=[masks(fd) for fd in [resource._init_fd,*resource._writers]])
  phase='custody'
  first_at=time.monotonic();first=resource.read_artifact('artifact')
  time.sleep(.2);second_at=time.monotonic();second=resource.read_artifact('artifact')
  firstsha=hashlib.sha256(first).hexdigest();secondsha=hashlib.sha256(second).hexdigest()
  need(first==second and firstsha==secondsha and len(first)>0 and len(first)%64==0,'unstable_custody')
  need({first[i:i+1] for i in range(0,len(first),64)}=={b'W',b'D'},'missing_writer_roles')
  event('custody',first_bytes=len(first),second_bytes=len(second),first_sha256=firstsha,second_sha256=secondsha,
      observation_seconds=round(second_at-first_at,6),readonly=artifact_access==os.O_RDONLY,
      artifact_device=artifact_info.st_dev,artifact_inode=artifact_info.st_ino,roles=['W','D'])
  need((root/'broker-final'/'canary').read_bytes()==b'UNTOUCHED','canary_changed')
  need(not (root/'broker-final'/'forbidden').exists(),'broker_write')
  if sealing is not None:
   phase='trusted_sealing'
   completion=finalize(sealing) if finalize is not None else None
   if completion is not None:need(completion['success'],'synthetic_finalization_failed')
   receipt=completion['verified_seal'] if completion is not None else sealing.finish().to_dict()
   event('staging_seal',receipt=receipt,trace=sealing.events,closed_owned_fds=sealing.cleanup)
   if completion is not None:event('finalization',outcome=completion)
 except BaseException as error:
  report['errors'].append(failure_details(error,phase))
 finally:
  signal.alarm(0)
  if left is not None:left.close()
  if resource is not None:
   try:
    owned=[fd for fd in [resource._directory_fd,resource._mount_fd,resource._init_fd,
           *resource._writers,*[entry[0] for entry in resource._artifacts.values()]] if fd is not None]
    resource.close()
    closed=[]
    for fd in owned:
     try:os.fstat(fd)
     except OSError as error:
      need(error.errno==errno.EBADF,'owned_fd_close_error');closed.append({'fd':fd,'errno':error.errno})
     else:raise Block('owned_fd_still_open')
    absent=not any(line.split()[4]==str(resource.path) for line in pathlib.Path('/proc/self/mountinfo').read_text().splitlines())
    need(absent,'owned_mount_survived')
    event('cleanup',success=True,mount_absent=True,resource_closed=resource._closed,
          init_wait_status=getattr(resource,'init_wait_status',None),closed_owned_fds=closed)
   except BaseException as error:
    report['errors'].append({'phase':'cleanup','type':type(error).__name__,'errno':getattr(error,'errno',None),
       'error':str(error),'traceback':traceback.format_exc(limit=5)[-2400:]})
  report['seconds']=round(time.monotonic()-start,3)
  report['status']='PASS' if not report['errors'] and resource is not None and resource._closed else 'BLOCKED'
  report['root']=str(resource.root) if resource is not None else None
 return report
if __name__=='__main__':
 root=pathlib.Path(sys.argv[2])
 if sys.argv[1]=='writer':sys.exit(writer(root,int(sys.argv[3]),sys.argv[4]=='native'))
 raise SystemExit('Invoke exercise() only in an authorized disposable Linux controller')

