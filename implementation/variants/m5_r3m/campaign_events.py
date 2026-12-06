"""Wake on real checkpoints or child exits; ordinary GPU checks remain hourly."""
import ctypes,json,os,struct,threading
from pathlib import Path
WAKE=threading.Event()

def process_token(pid):
    try:return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except (FileNotFoundError,ProcessLookupError):return None

def register_process(pid,kind):
    destination=os.environ.get("RMB_PROCESS_REGISTRY")
    if not destination:return
    # Registration happens serially in the coordinator; supervisor has its own file.
    path=Path(destination)
    rows=json.loads(path.read_text()) if path.exists() else []
    rows.append({"pid":pid,"start_token":process_token(pid),"kind":kind})
    temporary=path.with_suffix(".tmp");temporary.write_text(json.dumps(rows,indent=2)+"\n");temporary.replace(path)

def watch_child(child):
    def wait():
        child.wait();WAKE.set()
    threading.Thread(target=wait,daemon=True).start()

def watch_checkpoints(paths):
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(0)
    if fd<0:raise OSError(ctypes.get_errno(),"inotify_init1")
    for path in paths:
        Path(path).mkdir(parents=True,exist_ok=True)
        if libc.inotify_add_watch(fd,os.fsencode(path),0x80)<0:
            raise OSError(ctypes.get_errno(),"inotify_add_watch")
    def watch():
        while True:
            data=os.read(fd,65536);offset=0
            while offset<len(data):
                _,_,_,length=struct.unpack_from("iIII",data,offset)
                name=data[offset+16:offset+16+length].split(b"\0",1)[0].decode()
                offset+=16+length
                if name.startswith("epoch_") and name.endswith(".pt"):WAKE.set()
    threading.Thread(target=watch,daemon=True).start()
