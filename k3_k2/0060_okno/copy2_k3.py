# к3 0060: shutil.copy2 / copytree и cp -p переносят mtime источника; ctime у копии — время записи.
import inspect, os, shutil, sys, tempfile, time
d = tempfile.mkdtemp(dir=sys.argv[1] if len(sys.argv) > 1 else None)
try:
    src = os.path.join(d, "src.json"); open(src, "w").write('{"a":1}')
    old = time.time() - 72 * 3600; os.utime(src, (old, old))
    shutil.copy2(src, os.path.join(d, "copy2.json"))
    os.system(f"cp -p '{src}' '{d}/cp_p.json'")
    os.mkdir(os.path.join(d, "tree")); shutil.copy(src, os.path.join(d, "tree", "t.json")); os.utime(os.path.join(d, "tree", "t.json"), (old, old))
    shutil.copytree(os.path.join(d, "tree"), os.path.join(d, "tree_copy"))
    now = time.time()
    for f in ["copy2.json", "cp_p.json", "tree_copy/t.json"]:
        s = os.stat(os.path.join(d, f))
        print(f"{f}: mtime {((now - s.st_mtime) / 3600):.0f} ч назад, ctime {((now - s.st_ctime) / 3600):.0f} ч назад")
    print("copytree copy_function по умолчанию:", inspect.signature(shutil.copytree).parameters["copy_function"].default.__name__)
finally:
    shutil.rmtree(d)
