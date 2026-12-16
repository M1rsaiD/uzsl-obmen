"""к1: проверка конфиденциальности git-репозитория перед открытием — ВСЕ коммиты всех веток, не только вершина.
Запуск: python3 scan_k1.py /путь/к/репо [private_patterns.txt]
private_patterns.txt — по одному регулярному выражению в строке (имена участников, ведущих, каналов);
держать только на лабораторном ПК. Совпадения с частными шаблонами печатаются меткой, без текста.
Код выхода 0 — чисто, 1 — есть находки (коммит, путь, причина).
ред. 2 (16.12, по 0119 к2): .gz распаковывается и читается; фолд other; e-mail и подписи ИИ в метаданных коммитов.
ред. 3 (16.12, по 0084 к3): упоминание imo-ishora.uz разрешено, находка — только ссылка с путём (id/URL видео N02)."""
import gzip, re, subprocess, sys
repo = sys.argv[1]
priv = [re.compile(l.strip(), re.I) for l in open(sys.argv[2], encoding='utf-8') if l.strip()] if len(sys.argv) > 2 else []
git = lambda *a: subprocess.run(['git', '-C', repo, *a], capture_output=True, check=True).stdout
BAD_EXT = re.compile(r'\.(npz|npy|pt|pth|ckpt|safetensors|onnx|tflite|task|h5|pkl|pickle|joblib|mp4|avi|mov|mkv|webm|zip|tar|tgz|7z)$', re.I)
REVIEW_EXT = re.compile(r'\.(png|jpe?g|gif|bmp|webp|pdf)$', re.I)  # кадры с лицами — смотреть глазами
OTHER = re.compile(r'(^|/)other(/|__|\.|$)', re.I)                  # фолд other (S06, S10) не публикуется
PATTERNS = {
    'Logos': re.compile(r'logos', re.I),
    'ссылка на страницу imo-ishora (id/URL видео N02)': re.compile(r'imo[-_ ]?ishora\.uz/\S+', re.I),  # упоминание сайта разрешено (автор 16.12, 0084)
    'видео-ссылка': re.compile(r'youtu\.be/|youtube\.com/|t\.me/|instagram\.com/|tiktok\.com/|vk\.com/video', re.I),
    'личный путь': re.compile(r'/home/(?!runner|user\b)[a-z][\w.-]+|/Users/\w+|C:\\\\Users\\\\\w+', re.I),
    'e-mail': re.compile(r'[\w.+-]+@[\w-]+\.[a-z]{2,}', re.I),
    'токен': re.compile(r'ghp_[A-Za-z0-9]{20,}|github_pat_\w{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}'),
}
AI_SIGN = re.compile(r'Co-Authored-By:.*(Claude|anthropic)|Claude-Session:', re.I)

def scan_text(text, where, hits):
    for name, rx in PATTERNS.items():
        m = rx.search(text)
        if m: hits.append((*where, f'{name}: «{m.group(0)[:60]}»'))
    for i, rx in enumerate(priv):
        if rx.search(text): hits.append((*where, f'частный шаблон {i}'))  # текст совпадения не печатается

def main():
    revs = git('rev-list', '--all').decode().split()
    seen, hits = set(), []
    for c in revs:
        for line in git('ls-tree', '-r', '-l', c).decode().splitlines():
            meta, path = line.split('\t', 1); _, typ, blob, size = meta.split()
            if typ != 'blob' or blob in seen: continue
            seen.add(blob); w = (c, path)
            if BAD_EXT.search(path): hits.append((*w, 'запрещённый тип файла'))
            elif REVIEW_EXT.search(path): hits.append((*w, 'изображение/PDF — проверить глазами'))
            if OTHER.search(path): hits.append((*w, 'фолд other'))
            if size != '-' and int(size) > 5_000_000: hits.append((*w, f'размер {int(size)/1e6:.1f} МБ'))
            raw = git('cat-file', '-p', blob)
            if path.endswith('.gz'):
                try: raw = gzip.decompress(raw)
                except OSError: hits.append((*w, 'gz не распаковывается — проверить вручную')); continue
            scan_text(path + '\n' + raw.decode('utf-8', 'replace'), w, hits)
    for c in revs:  # метаданные: автор, коммитер, сообщение
        msg = git('log', '-1', '--format=%an <%ae>%n%cn <%ce>%n%B', c).decode()
        w = (c, '(метаданные коммита)')
        for mail in set(re.findall(r'<([^>]+)>', msg.split('\n', 2)[0] + msg.split('\n', 2)[1])):
            if not mail.endswith('users.noreply.github.com'):
                hits.append((*w, f'e-mail не noreply: домен {mail.split("@")[-1]}'))
        if AI_SIGN.search(msg): hits.append((*w, 'подпись ИИ в сообщении'))
        for i, rx in enumerate(priv):
            if rx.search(msg): hits.append((*w, f'частный шаблон {i}'))
    print(f'коммитов: {len(revs)}, уникальных файлов: {len(seen)}, находок: {len(hits)}')
    for h in hits: print(f'{h[0][:7]}  {h[1]}  —  {h[2]}')
    return 1 if hits else 0

if __name__ == '__main__':
    sys.exit(main())
