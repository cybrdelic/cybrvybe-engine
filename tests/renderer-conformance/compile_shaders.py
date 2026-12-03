"""Optional Linux smoke test for affected Aether Vulkan 1.3 compute shaders."""
import ctypes as C, ctypes.util, re, sys
from pathlib import Path

shaderc=C.CDLL(ctypes.util.find_library('shaderc'))
def get(name,result,*args):
    fn=getattr(shaderc,'shaderc_'+name)
    fn.restype=result;fn.argtypes=args
    return fn
ptr=C.c_void_p; string=C.c_char_p; integer=C.c_int
init=get('compiler_initialize',ptr)
options=get('compile_options_initialize',ptr)
target=get('compile_options_set_target_env',None,ptr,integer,C.c_uint)
compile_spv=get('compile_into_spv',ptr,ptr,string,C.c_size_t,integer,string,string,ptr)
status=get('result_get_compilation_status',integer,ptr)
error=get('result_get_error_message',string,ptr)
size=get('result_get_length',C.c_size_t,ptr)
done=get('result_release',None,ptr)
stop=get('compiler_release',None,ptr)
opt_stop=get('compile_options_release',None,ptr)
def expand(path):
    return re.sub(r'^\s*#include "([^"]+)"\s*$',lambda m:'\n'+expand(path.parent/m.group(1)),
                  path.read_text(),flags=re.M)
root=Path(sys.argv[1])
compiler=init()
opts=options()
target(opts,0,(1<<22)|(3<<12)) # shaderc_target_env_vulkan, Vulkan 1.3
try:
    for name in ('pathtrace.comp','temporal.comp'):
        src=expand(root/name).encode()
        result=compile_spv(compiler,src,len(src),2,name.encode(),b'main',opts)
        try:
            if status(result): raise RuntimeError(error(result).decode())
            print(f'{name}: Vulkan 1.3 SPIR-V compile passed ({size(result)} bytes)')
        finally:done(result)
finally:
    opt_stop(opts)
    stop(compiler)
