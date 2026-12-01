cd $P/code
rm -f $P/logs/epfl_score.out $P/logs/bev.out
python epfl_score.py --device cuda > $P/logs/epfl_score.out 2>&1
for D in mmp_cafe_shop mmp_industry_safety mmp_lobby mmp_office mmp_retail; do
  python bev.py --domain $D --split test --rec 0 --n 40 --device cuda >> $P/logs/bev.out 2>&1
done
python bev.py --domain wildtrack --split val --n 40 --device cuda >> $P/logs/bev.out 2>&1
python bev.py --domain multiviewx --split val --n 40 --device cuda >> $P/logs/bev.out 2>&1
