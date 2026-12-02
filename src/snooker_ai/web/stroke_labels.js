export function renderStrokeLabels(container, metrics) {
  const labels = metrics?.labels || [];
  const chips = labels.map(({kind, success}) => {
    const chip = document.createElement('span');
    chip.className = 'stroke-label';
    chip.dataset.result = success === true ? 'success' : success === false ? 'failure' : 'unknown';
    chip.textContent = kind + ' · ' + (success === true ? '成功' : success === false ? '失败' : '未判定');
    if (kind === 'safety' && metrics.opponent_easy_direct_pot) chip.title = '漏给对手简单进攻机会';
    return chip;
  });
  container.replaceChildren(...chips);
  container.hidden = !chips.length;
}
