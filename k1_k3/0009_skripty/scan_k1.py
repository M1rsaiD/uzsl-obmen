"""к1: проверка конфиденциальности git-репозитория перед открытием — ВСЕ коммиты всех веток, не только вершина.
Запуск: python3 scan_k1.py /путь/к/репо [private_patterns.txt]
private_patterns.txt — по одному регулярному выражению в строке (имена участников, ведущих, каналов);
держать только на лабораторном ПК, в репозитории и в обмене его быть не должно.
Код выхода 0 — чисто, 1 — есть находки (печатаются: коммит, путь, причина)."""
import re, subprocess, sys
repo = sys.argv[1]
priv = [re.compile(l.strip(), re.I) for l in open(sys.argv[2], encoding='utf-8') if l.strip()] if len(sys.argv) > 2 else []
git = lambda *a: subprocess.run(['git', '-C', repo, *a], capture_output=True, check=True).stdout
BAD_EXT = re.compile(r'\.(npz|npy|pt|pth|ckpt|safetensors|onnx|tflite|task|h5|pkl|pickle|joblib|mp4|avi|mov|mkv|webm|zip|tar|gz|7z)$', re.I)
REVIEW_EXT = re.compile(r'\.(png|jpe?g|gif|bmp|webp|pdf)$', re.I)  # кадры с лицами? — смотреть глазами
PATTERNS = {
    'Logos': re.compile(r'logos', re.I),
    'imo-ishora': re.compile(r'imo[-_ ]?ishora', re.I),
    'видео-ссылка': re.compile(r'youtu\.?be|youtube\.com|t\.me/|instagram\.com|tiktok\.com|vk\.com/video', re.I),
    'личный путь': re.compile(r'/home/(?!runner|user\b)[a-z][\w.-]+|/Users/\w+|C:\\\\Users\\\\\w+', re.I),
    'e-mail': re.compile(r'[\w.+-]+@[\w-]+\.[\w.]+'),
    'токен': re.compile(r'ghp_[A-Za-z0-9]{20,}|github_pat_\w{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}'),
}
seen, hits = set(), []
for c in git('rev-list', '--all').decode().split():
    for line in git('ls-tree', '-r', '-l', c).decode().splitlines():
        meta, path = line.split('\t', 1); _, typ, blob, size = meta.split()
        if typ != 'blob' or blob in seen: continue
        seen.add(blob)
        if BAD_EXT.search(path): hits.append((c, path, 'запрещённый тип файла'))
        elif REVIEW_EXT.search(path): hits.append((c, path, 'изображение/PDF — проверить глазами'))
        if size != '-' and int(size) > 5_000_000: hits.append((c, path, f'размер {int(size)/1e6:.1f} МБ'))
        text = git('cat-file', '-p', blob).decode('utf-8', 'replace')
        for name, rx in [*PATTERNS.items(), *[(f'частный шаблон {i}', r) for i, r in enumerate(priv)]]:
            m = rx.search(path) or rx.search(text)
            if m: hits.append((c, path, f'{name}: «{m.group(0)[:60]}»'))
for c in git('rev-list', '--all').decode().split():  # метаданные коммитов (автор, e-mail, сообщение)
    msg = git('log', '-1', '--format=%an <%ae>%n%cn <%ce>%n%B', c).decode()
    for i, r in enumerate(priv):
        if r.search(msg): hits.append((c, '(сообщение коммита)', f'частный шаблон {i}'))
print(f'коммитов: {len(git("rev-list", "--all").split())}, уникальных файлов: {len(seen)}, находок: {len(hits)}')
for h in hits: print(f'{h[0][:7]}  {h[1]}  —  {h[2]}')
sys.exit(1 if hits else 0)
