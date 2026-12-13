#!/usr/bin/env python3
"""Opt-in, content-addressed cache for explicit-source Verilator --build jobs.

Unsupported command forms run uncached. Never replace existing non-cache output
directories. Cache entries own their source snapshots and are locked until complete.
"""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from tools.lib import experiment_config
from tools.maintenance.project_storage import ROOT, candidate, digest

CACHE=ROOT/'build/cache/verilator'
SOURCES={'.sv','.v','.cpp','.cc','.c'}
BOOL={'-Wall','-Wno-fatal','--assert','--cc','--exe','--build','--binary','--timing',
      '--trace','--trace-fst'}
PAIRS={'--top-module','--Mdir','-j','-CFLAGS'}


class Uncacheable(ValueError):pass


def parse(args):
    if not ('--build' in args or '--binary' in args):raise Uncacheable('Not a build invocation')
    normalized=[];inputs=[];dest=None;top=None;i=0
    while i<len(args):
        arg=args[i]
        if arg in PAIRS:
            if i+1==len(args):raise Uncacheable('Missing option value')
            value=args[i+1];i+=2
            if arg=='--Mdir':
                if dest is not None:raise Uncacheable('Multiple output directories')
                dest=Path(os.path.abspath(value));continue
            if arg=='--top-module':top=value
            if arg=='-j':continue  # Parallel build count does not change the model.
            if arg=='-CFLAGS' and not re.fullmatch(r'[-A-Za-z0-9_= .+]*',value):
                raise Uncacheable('CFLAGS require untracked external dependencies')
            if arg=='-CFLAGS' and any(x in value for x in ('-I','-include','-DVERILATOR_ROOT','-DPASSIVE_AUDIT')):
                raise Uncacheable('External/observer includes not supported by this cache')
            normalized.extend((arg,value));continue
        if arg in BOOL or arg.startswith('-Wno-') or arg.startswith('-G'):
            normalized.append(arg);i+=1;continue
        path=Path(arg)
        if path.suffix not in SOURCES or not path.is_file():raise Uncacheable(f'Unsupported option/input: {arg}')
        path=path.resolve()
        if path.suffix in ('.sv','.v') and re.search(r'`include\s',path.read_text()):
            raise Uncacheable('RTL includes require explicit dependency support')
        # Include all adjacent local headers conservatively, even inactive includes.
        headers=sorted(path.parent.glob('*.h')) if path.suffix in ('.cpp','.cc','.c') else []
        if headers or path.suffix in ('.cpp','.cc','.c'):
            for unit in (path,*headers):
                quoted=re.findall(r'^\s*#\s*include\s*"([^"]+)"',unit.read_text(),re.M)
                # Relative/absolute external headers would escape the snapshot.
                # Unknown simple local names fail compilation if not supplied;
                # generated V*.h and conditional audit headers need no copying.
                if any('/' in name or '\\' in name or not name.endswith('.h') for name in quoted):
                    raise Uncacheable('C++ include path is outside the qualified local-header snapshot')
        item={'name':path.name,'sha256':digest(path),'headers':{p.name:digest(p) for p in headers}}
        normalized.append({'input':item});inputs.append((path,headers));i+=1
    if dest is None or top is None or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',top):
        raise Uncacheable('Explicit --Mdir and --top-module required')
    if not inputs:raise Uncacheable('No source files')
    return normalized,inputs,dest,top


def cache_key(normalized,toolchain):
    return hashlib.sha256(json.dumps({'schema':1,'command':normalized,'toolchain':toolchain},sort_keys=True).encode()).hexdigest()


def fingerprint(real):
    """The toolchain identity of a build with the Verilator executable real."""
    real=Path(real)
    # Unusual compiler/environment overrides are passed through without caching.
    for var in ('CXX','CC','CXXFLAGS','CPPFLAGS','CFLAGS','LDFLAGS','VERILATOR_ROOT','SYSTEMC_INCLUDE','SYSTEMC_LIBDIR',
                'CPATH','C_INCLUDE_PATH','CPLUS_INCLUDE_PATH','LIBRARY_PATH','LD_PRELOAD',
                'MAKEFLAGS','MAKEFILES','OBJCACHE','AR'):
        if os.environ.get(var):raise Uncacheable(f'{var} override is not cache-qualified')
    inc=experiment_config.verilator_include(real)
    cxx=Path(shutil.which('g++') or '')
    if not cxx.is_file():raise Uncacheable('g++ unavailable')
    return {'verilator':subprocess.check_output([str(real),'--version'],text=True).strip(),
            'verilator_script_sha256':digest(real),'verilator_binary_sha256':digest(real.parent/'verilator_bin'),
            'g++':subprocess.check_output([str(cxx),'--version'],text=True).splitlines()[0],
            'g++_sha256':digest(cxx),'machine':platform.machine(),
            'wrapper_sha256':digest(Path(__file__)),
            'runtime_sha256':{str(p.relative_to(inc)):digest(p) for p in sorted(inc.rglob('*'))
                              if p.is_file() and p.suffix in ('.h','.cpp','.mk')}}


def validate_entry(entry,key):
    m=json.loads((entry/'complete.json').read_text())
    if m.get('key')!=key or m.get('status')!='PASS':raise ValueError('Incomplete model cache')
    for relative,value in m['outputs'].items():
        p=entry/'obj'/relative
        if p.is_symlink() or not p.is_file() or digest(p)!=value:raise ValueError(f'Corrupt cached model: {p}')
    for relative,value in m['snapshot'].items():
        p=entry/relative
        if not p.is_file() or digest(p)!=value:raise ValueError(f'Corrupt source snapshot: {p}')
    return m


def attach(dest,obj):
    # Destination can be a matching existing cache link, never someone else's dir.
    if dest.is_symlink():
        if dest.resolve()!=obj.resolve():raise ValueError(f'Existing link has a different target: {dest}')
        return
    if dest.exists():raise ValueError(f'Refusing to replace existing output directory: {dest}')
    if not any(dest.is_relative_to(ROOT/x) for x in ('build','obj_dir')):
        raise ValueError('Cached output directory must stay under project build/ or obj_dir/')
    if any(x in ('dc','vcs','vivado') for x in dest.relative_to(ROOT).parts):
        raise ValueError('Commercial directories are protected')
    if dest.parent.resolve()!=dest.parent:raise ValueError('Symlink output parent not supported')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.symlink_to(os.path.relpath(obj,dest.parent),target_is_directory=True)


def build_or_reuse(args,real):
    normalized,inputs,dest,top=parse(args);toolchain=fingerprint(real);key=cache_key(normalized,toolchain)
    entry=CACHE/key
    # Reject an occupied destination before doing expensive work.
    if dest.exists() or dest.is_symlink():
        if not dest.is_symlink() or dest.resolve()!=(entry/'obj').resolve():
            raise ValueError(f'Output exists; use a new run directory: {dest}')
    if not any(dest.is_relative_to(ROOT/x) for x in ('build','obj_dir')):
        raise ValueError('Output outside project build/obj_dir')
    if any(x in ('dc','vcs','vivado') for x in dest.relative_to(ROOT).parts):
        raise ValueError('Commercial directories are protected')
    (CACHE/'locks').mkdir(parents=True,exist_ok=True)
    with (CACHE/'locks'/f'{key}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if entry.exists():
            if not entry.resolve().is_relative_to(CACHE/'attempts'):
                raise ValueError('Cache key resolves outside its owned attempts directory')
            validate_entry(entry,key);print(f'[verilator-cache] HIT {key}',flush=True)
        else:
            attempts=CACHE/'attempts';attempts.mkdir(exist_ok=True)
            stage=Path(tempfile.mkdtemp(prefix=key[:16]+'-',dir=attempts))
            rewritten=list(args);mapping={};snapshot={}
            descriptions=[x['input'] for x in normalized if isinstance(x,dict)]
            for index,(source,headers) in enumerate(inputs):
                target=stage/'sources'/str(index);target.mkdir(parents=True)
                for original in (source,*headers):
                    copied=target/original.name;shutil.copy2(original,copied)
                    snapshot[str(copied.relative_to(stage))]=digest(copied)
                    desc=descriptions[index]
                    expected=desc['sha256'] if original==source else desc['headers'][original.name]
                    if digest(copied)!=expected:raise RuntimeError(f'Input changed while snapshotting: {original}')
                mapping[str(source)]=str(target/source.name)
            i=0
            while i<len(rewritten):
                if rewritten[i] in PAIRS:
                    if rewritten[i]=='--Mdir':rewritten[i+1]=str(stage/'obj')
                    i+=2;continue
                if Path(rewritten[i]).is_file():
                    rewritten[i]=mapping.get(str(Path(rewritten[i]).resolve()),rewritten[i])
                i+=1
            print(f'[verilator-cache] MISS {key}; building {stage}',flush=True)
            result=subprocess.run([str(real),*rewritten],cwd=ROOT)
            if result.returncode:
                raise RuntimeError(f'Build failed ({result.returncode}); retained attempt {stage}')
            binary=stage/'obj'/('V'+top)
            if not binary.is_file():raise RuntimeError('Completed build lacks expected simulator')
            # Our own compiler has exited under the per-key lock: PCH can go now.
            removed=[]
            for p in (stage/'obj').glob('*.gch'):
                item=candidate(ROOT,p,0)
                if item:
                    p.unlink();removed.append({'name':p.name,'bytes':item['signature']['allocated']})
            outputs={str(p.relative_to(stage/'obj')):digest(p) for p in sorted((stage/'obj').rglob('*')) if p.is_file()}
            m={'status':'PASS','key':key,'command':normalized,'toolchain':toolchain,'snapshot':snapshot,
               'outputs':outputs,'removed_pch':removed,'top':top}
            (stage/'complete.json').write_text(json.dumps(m,indent=2)+'\n')
            # Keep the build path stable: generated makefiles embed stage paths.
            # The published key is an alias to a complete, immutable attempt.
            entry.symlink_to(os.path.relpath(stage,CACHE),target_is_directory=True)
            validate_entry(entry,key)
        attach(dest,entry/'obj')
    return 0


def wrapped(argv):
    """The Verilator to run and its arguments: an optional leading --wrapped-verilator EXECUTABLE, else the
    configured tools.verilator. Only that leading pair is ours; every other argument is Verilator's."""
    parser=argparse.ArgumentParser(prog='verilator_cached.py',add_help=False,allow_abbrev=False)
    parser.add_argument('--wrapped-verilator',default=experiment_config.tool('verilator',experiment_config.PATH))
    ours=argv[:2] if argv[:1]==['--wrapped-verilator'] else []
    return parser.parse_args(ours).wrapped_verilator,argv[len(ours):]


def main():
    real,args=wrapped(sys.argv[1:])
    try:return build_or_reuse(args,real)
    except Uncacheable as exc:
        print(f'[verilator-cache] BYPASS: {exc}',flush=True)
        if '--Mdir' in args and args.index('--Mdir')+1<len(args):
            dest=Path(args[args.index('--Mdir')+1])
            if dest.is_symlink():
                print('[verilator-cache] Refusing uncached overwrite through an output symlink',file=sys.stderr)
                return 2
        return subprocess.call([str(real),*args])
    except (ValueError,RuntimeError,OSError) as exc:
        print(f'[verilator-cache] ERROR: {exc}',file=sys.stderr);return 2


if __name__=='__main__':sys.exit(main())
