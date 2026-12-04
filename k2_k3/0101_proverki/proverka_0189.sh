#!/bin/bash
# к2 0189: счёт отбракованных при выгрузке прогонов — без столбца 4 (числа теста), без имён фолдов
cd ~/uzsign/osnovnaya_model
echo "строк в export_failed.tsv: $(wc -l < runs/TURNIR/export_failed.tsv)"
echo "уникальных прогонов: $(cut -f3 runs/TURNIR/export_failed.tsv | sort -u | wc -l)"
echo "по ячейкам (серия/набор/модель/рецепт/старт):"
cut -f3 runs/TURNIR/export_failed.tsv | sort -u | awk -F/ '{for(i=1;i<=NF;i++) if($i=="runs"){s=i;break}; if($(s+1)=="TURNIR") print "TURNIR/"$(s+3)"/"$(s+4)"/"$(s+5)"/"$(s+6); else print $(s+1)"/"$(s+2)}' | sort | uniq -c
echo "у всех есть best.pt и metrics.json:"
cut -f3 runs/TURNIR/export_failed.tsv | sort -u | while read p; do echo "best=$([ -f $p/best.pt ] && echo 1 || echo 0) metrics=$([ -f $p/metrics.json ] && echo 1 || echo 0)"; done | sort | uniq -c
echo "журнал обучения, последний статус по пути:"
awk -F, 'NR>1{l[$3]=$4} END{for(k in l)c[l[k]]++; for(s in c) print s, c[s]}' runs/TURNIR/train_journal.csv
echo "HEAD: $(git rev-parse --short HEAD)"
