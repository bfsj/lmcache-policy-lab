"""Recreate the 4090 build in a fresh venv, alongside build/toolkit. See README."""
import os,sys,tarfile,sysconfig,hashlib,shutil
from pathlib import Path
from setuptools import Distribution
if sys.prefix == sys.base_prefix:
    raise RuntimeError("Use a dedicated virtual environment.")
base=Path(sys.prefix).parent/'build'
source=base/'lmcache-0.5.9.tar.gz'
if hashlib.sha256(source.read_bytes()).hexdigest()!='226a729050a9163575af938a7bdd1feca174e3f4f5dfac2b3b3ba7925a71000b':
    raise ValueError("LMCache source differs from the tested release")
with tarfile.open(source) as bundle:
 bundle.extractall(base,members=[i for i in bundle if '/setup_extensions/' in i.name or '/csrc/' in i.name],filter='data')
os.chdir(base/'lmcache-0.5.9')
sys.path.insert(0,os.getcwd())
packages=Path(sysconfig.get_path("purelib"))
cuda=base/'toolkit/nvidia/cu13'
lib=base/'link'
lib.mkdir(exist_ok=True)
if not (lib/'libcudart.so').exists(): (lib/'libcudart.so').symlink_to(cuda/'lib/libcudart.so.13')
os.environ.update(CUDA_HOME=str(cuda),PATH=str(cuda/'bin')+':'+str(Path(sys.base_prefix)/'bin')+':'+os.environ["PATH"],
  MAX_JOBS='3',NVCC_THREADS='1',TORCH_CUDA_ARCH_LIST='8.9',CFLAGS='-g0',CXXFLAGS='-g0',CPATH=str(cuda/'include/cccl')+':'+str(packages/'nvidia/cu13/include'),LIBRARY_PATH=str(lib))
from setup_extensions.build_profiles.cuda import CudaProfile
modules,cmds=CudaProfile().build()
from setup_extensions.common_cpp import build_common_cpp
extras,_=build_common_cpp(CudaProfile())
modules.extend(m for m in extras if m.name=='lmcache.lmcache_native')
out=base/'overlay2'
if not (out/'lmcache').exists():
 shutil.copytree(packages/'lmcache',out/'lmcache',ignore=shutil.ignore_patterns('cuda_ops*.so','lmcache_native*.so','__pycache__'))
os.environ['SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE']='0.5.9'
dist=Distribution({'name':'lmcache','ext_modules':modules,'cmdclass':cmds})
cmd=dist.get_command_obj('build_ext')
cmd.build_lib=str(out)
cmd.build_temp=str(base/'obj')
dist.run_command('build_ext')
print('extension',list((out/'lmcache').glob('cuda_ops*')))
