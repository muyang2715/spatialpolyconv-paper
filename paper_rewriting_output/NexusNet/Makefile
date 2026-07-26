# RibNex-MI —— 复现入口
#
#   make help          列出所有目标
#   make smoke         全流程冒烟测试（合成数据，几分钟内跑完）
#   make paper         合并 LaTeX 片段并编译（图件缺失时自动占位）
#   make experiments   跑完整实验（需要真实数据，耗时长）
#
# 所有 Python 通过 $(PY) 调用，确保用的是项目 venv 而非系统 Python。

PY      := ./.venv/bin/python
PYTEST  := $(PY) -m pytest
SCRIPTS := scripts
SEED    ?= 42
DEVICE  ?= cpu

# latexmk 是 perl 脚本；macOS 上没有 C.UTF-8，不改会 panic 退出
export LC_ALL := en_US.UTF-8
export LANG   := en_US.UTF-8

.DEFAULT_GOAL := help
.PHONY: help env test lint smoke paper paper-check figures \
        audit preprocess features graph baselines nexusnet \
        main ablation robustness crossdataset fewshot glove summarize \
        experiments clean clean-paper clean-outputs

# ---------------------------------------------------------------- 帮助
help:
	@echo "RibNex-MI 目标一览"
	@echo ""
	@echo "  环境与检查"
	@echo "    make env            打印关键依赖版本"
	@echo "    make test           跑单元测试"
	@echo "    make smoke          全流程冒烟（合成数据，--dry-run）"
	@echo ""
	@echo "  论文"
	@echo "    make paper          合并片段 + 编译 PDF"
	@echo "    make paper-check    只做一致性检查（引用/悬空引用/编造数值扫描）"
	@echo "    make figures        重新生成示意图"
	@echo ""
	@echo "  实验（按顺序；需要 data/raw/ 下的真实数据）"
	@echo "    make audit          00 数据审计"
	@echo "    make preprocess     01 滤波与试次切分"
	@echo "    make features       02 SPD -> 会话对齐 -> 切空间 -> 节点纤维"
	@echo "    make graph          03 共享底空间与 Nexus 关系"
	@echo "    make baselines      10/11 传统与黎曼基线"
	@echo "    make nexusnet       12 复现原版 NexusNet"
	@echo "    make main           21 被试内跨会话主结果"
	@echo "    make fewshot        22/23 LOSO 与少样本"
	@echo "    make ablation       30 消融"
	@echo "    make robustness     31 鲁棒性"
	@echo "    make crossdataset   40 跨数据集"
	@echo "    make glove          50 气动手套概念验证（默认 --dry-run）"
	@echo "    make summarize      60 汇总为论文表格"
	@echo "    make experiments    以上实验依次执行"
	@echo ""
	@echo "  清理"
	@echo "    make clean-paper    删除 LaTeX 中间产物"
	@echo "    make clean-outputs  删除 outputs/（会丢失实验结果，谨慎）"

# ---------------------------------------------------------------- 环境
env:
	@$(PY) -c "import sys, platform; print('python  ', sys.version.split()[0], platform.machine())"
	@$(PY) -c "import numpy; print('numpy   ', numpy.__version__)"
	@$(PY) -c "import scipy; print('scipy   ', scipy.__version__)"
	@$(PY) -c "import sklearn; print('sklearn ', sklearn.__version__)"
	@$(PY) -c "import torch; print('torch   ', torch.__version__, '| mps', torch.backends.mps.is_available(), '| cuda', torch.cuda.is_available())"
	@$(PY) -c "import mne; print('mne     ', mne.__version__)" 2>/dev/null || echo "mne      (未安装)"
	@$(PY) -c "import pyriemann; print('pyriemann', pyriemann.__version__)" 2>/dev/null || echo "pyriemann (未安装)"
	@command -v xelatex >/dev/null && echo "xelatex  OK" || echo "xelatex  缺失"

test:
	$(PYTEST) tests/ -q

# 冒烟：所有脚本走 --dry-run（合成数据 + 极小规模），验证代码通路
# 注意：产出结果带 [SYNTHETIC] 标记，不得进入论文
smoke: test
	@echo "=== 冒烟测试（合成数据，结果不可用于论文）==="
	@set -e; for s in 00_verify_bci2a 01_preprocess_bci2a 02_build_spd_features \
	  03_build_nexus_graph 10_run_csp_baselines 11_run_riemann_baselines \
	  12_reproduce_nexusnet 21_run_cross_session 22_run_loso 23_run_few_shot \
	  30_run_ablation 31_run_robustness 40_run_cross_dataset 50_run_glove_demo; do \
	    if [ -f $(SCRIPTS)/$$s.py ]; then \
	      printf '  --> %-26s ' $$s; \
	      $(PY) $(SCRIPTS)/$$s.py --dry-run --seed $(SEED) >/tmp/ribnex_$$s.log 2>&1 \
	        && echo OK || { echo "失败（见 /tmp/ribnex_$$s.log）"; exit 1; }; \
	    else printf '  --  %-26s 尚未实现\n' $$s; fi; \
	  done
	@$(PY) $(SCRIPTS)/60_summarize_results.py || true

# ---------------------------------------------------------------- 论文
paper:
	$(PY) paper/assemble.py --compile --draft-figures

paper-check:
	$(PY) paper/assemble.py --check

figures:
	@set -e; for f in figures/make_fig1_architecture.py figures/make_fig2_fiber_bundle.py \
	  figures/make_graphical_abstract.py; do \
	    if [ -f $$f ]; then echo "  --> $$f"; $(PY) $$f; \
	    else echo "  --  $$f 尚未实现"; fi; \
	  done

# ---------------------------------------------------------------- 实验
audit:        ; $(PY) $(SCRIPTS)/00_verify_bci2a.py --seed $(SEED)
preprocess:   ; $(PY) $(SCRIPTS)/01_preprocess_bci2a.py --seed $(SEED)
features:     ; $(PY) $(SCRIPTS)/02_build_spd_features.py --seed $(SEED)
graph:        ; $(PY) $(SCRIPTS)/03_build_nexus_graph.py --seed $(SEED)

baselines:
	$(PY) $(SCRIPTS)/10_run_csp_baselines.py --seed $(SEED)
	$(PY) $(SCRIPTS)/11_run_riemann_baselines.py --seed $(SEED)

nexusnet:     ; $(PY) $(SCRIPTS)/12_reproduce_nexusnet.py --seed $(SEED) --device $(DEVICE)
main:         ; $(PY) $(SCRIPTS)/21_run_cross_session.py --seed $(SEED) --device $(DEVICE)

fewshot:
	$(PY) $(SCRIPTS)/22_run_loso.py --seed $(SEED) --device $(DEVICE)
	$(PY) $(SCRIPTS)/23_run_few_shot.py --seed $(SEED) --device $(DEVICE)

ablation:     ; $(PY) $(SCRIPTS)/30_run_ablation.py --seed $(SEED) --device $(DEVICE)
robustness:   ; $(PY) $(SCRIPTS)/31_run_robustness.py --seed $(SEED) --device $(DEVICE)
crossdataset: ; $(PY) $(SCRIPTS)/40_run_cross_dataset.py --seed $(SEED) --device $(DEVICE)
glove:        ; $(PY) $(SCRIPTS)/50_run_glove_demo.py --dry-run
summarize:    ; $(PY) $(SCRIPTS)/60_summarize_results.py

experiments: audit preprocess features graph baselines nexusnet main fewshot \
             ablation robustness crossdataset summarize
	@echo "实验全部完成。请核对 outputs/summary/ 并确认无 [SYNTHETIC] 结果混入。"

# ---------------------------------------------------------------- 清理
clean-paper:
	rm -f paper/*.aux paper/*.log paper/*.out paper/*.fls paper/*.fdb_latexmk \
	      paper/*.synctex.gz paper/*.xdv paper/*.toc paper/main_draftfig.*

clean-outputs:
	@echo "即将删除 outputs/ 下的全部实验结果。"
	@printf "确认请输入 yes: "; read ans; [ "$$ans" = yes ] && rm -rf outputs/* || echo "已取消"

clean: clean-paper
	find . -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
