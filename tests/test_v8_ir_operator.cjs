// Exercise the generated standalone file in Chromium, without a model download.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {execFileSync} = require('node:child_process');
const {chromium} = require('playwright-core');
const python = process.env.PYTHON || 'python3';

function generate(dir) {
    execFileSync(python, ['version/v8/tools/open_ir_visualizer_v8.py', '--generate',
        '--run', dir, '--html-only', '--strict-run-artifacts']);
    return path.join(dir, 'ir_report.html');
}

function fixture(dir) {
    const write = (name, obj) => {
        const file = path.join(dir, name + '.json');
        fs.writeFileSync(file, JSON.stringify(obj));
        return file;
    };
    for (const mode of ['prefill','decode']) {
        const config = {model:'fixture', model_name:'State fixture', num_layers:2,
            layer_attention_plan:[{layer:1, kv_source_layer:0, kv_policy:'share', attention_kind:'sliding'}]};
        const ops = ['residual_add','opaque','delta_rule','conv1d','unknown_example'].map((op,idx) =>
            ({idx, op, layer:idx % 2, section:'body', function:'test_' + idx, args:[]}));
        ops[1].resolved_execution = {op:'gemm',kernel_id:'fixture_map',
            implementation:{threading:{work_partition:['output_tiles']},geometry:{rows:8}}};
        ops[1].prefill_row_reduction = 'pairwise';
        ops[2].args = [{name:'state',expr:'A_RECURRENT_SSM_STATE'}];
        ops[3].args = [{name:'history',expr:'A_RECURRENT_CONV_STATE'}];
        write('layout_'+mode, {config, memory:{activations:{buffers:[
            {name:'recurrent_ssm_state',size:256,abs_offset:64,lifetime:'sequence',mutable:true}]}}});
        const call = write('lowered_'+mode+'_call',{format:'ck_call_ir',mode,config,operations:ops});
        const entries = ops.map(({op,layer,section,idx,function:kernel}) => ({
            mode,op,layer,section,call_idx:idx,kernel,start_us:100*idx,end_us:100*idx+100,
            time_us:100,cpu_time_us:150
        }));
        execFileSync(python, ['version/v8/scripts/xray_performance_attribution_v8.py',
            '--mode', mode, '--ck-profile', write('timing', {entries}), '--call-ir', call,
            '--ck-wall-ms','1','--ck-workers','2','--plan-speedup','2',
            '--json-out',path.join(dir,'performance_plan_'+mode+'.json')]);
        if (mode === 'prefill') fs.appendFileSync(call, '\n'); // stale digest
    }
    return generate(dir);
}

async function check(browser, file, synthetic) {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route(/^https?:/, route => route.abort());
    await page.goto(pathToFileURL(file).href);
    for (const width of [1440,1280,1024,768]) {
        await page.setViewportSize({width,height:800});
        assert.ok(await page.locator('.tabs [data-tab=profile]').isVisible());
        assert.deepEqual(await page.locator('.tabs .tab:visible').evaluateAll(tabs =>
            tabs.filter(t => t.getBoundingClientRect().right > innerWidth + 1).map(t=>t.textContent)), []);
    }
    await page.setViewportSize({width:1280,height:800});
    await page.locator('.tabs [data-tab=kernels]').click();
    const inspect = page.locator('#flowInspector');
    assert.equal(await page.locator('#graphContainer').isVisible(), false);
    assert.ok(await page.locator('#kernelFlow .kernel-node:visible').count());
    assert.ok(await page.locator('#kernelFlow').evaluate(el => el.getBoundingClientRect().top < innerHeight));
    const text = await inspect.textContent();
    if (!synthetic && text.includes('recurrent_conv_state_update') && text.includes('recurrent_core')) {
        assert.match(text,/recurrent_conv_state → recurrent_conv_state_update → recurrent_conv_state/);
        assert.match(text,/recurrent_ssm_state → recurrent_core → recurrent_ssm_state/);
    }
    if (synthetic) {
        for (const term of ['KV source L0 → L1','A_RECURRENT_SSM_STATE','A_RECURRENT_CONV_STATE',
                            'recurrent_ssm_state','output_tiles','pairwise','75.0%','Projected wall time'])
            assert.ok(text.includes(term),term);
    }
    await page.locator('#kernelFlow details > summary').first().click();
    assert.equal(await page.locator('#kernelFlow details .kernel-node:visible').count(),0);
    await page.locator('#kernelFlow details > summary').first().click();
    const layer = page.locator('#kernelFlow details .layer-header').first();
    await layer.press('Enter');
    assert.equal(await layer.getAttribute('aria-expanded'),'false');
    await layer.press('Enter');
    assert.equal(await layer.getAttribute('aria-expanded'),'true');
    await page.locator('#flowGraph').click();
    assert.ok(await page.locator('#graphContainer svg').count());
    const counts = await page.locator('#graphTypeFilters button').evaluateAll(buttons =>
        Object.fromEntries(buttons.map(b=>[b.dataset.type,Number(b.textContent.split(' ').pop())])));
    console.log(file, counts);
    if (synthetic) assert.deepEqual(counts,{tokenizer:1,residual:1,gemv:1,recurrent:1,convolution:1,other:1});
    await page.locator('#modeSelect').selectOption('prefill');
    if (synthetic) assert.match(await inspect.textContent(), /no matching trace/);
    await page.locator('#flowLinear').click();
    assert.equal(await page.locator('#graphContainer').isVisible(),false);
    await page.locator('#kernelFlow .kernel-node button').first().click({timeout:3000});
    assert.equal(await page.locator('#explainOpSelect').inputValue(),'call:0');
    assert.deepEqual(errors,[]);
    await page.close();
}

(async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(),'cke-ir-flow-'));
    const browser = await chromium.launch({executablePath:process.env.CHROME || 'google-chrome'});
    try {
        await check(browser,fixture(dir),true);
        for (const file of process.argv.slice(2)) await check(browser,file,false);
    } finally {
        await browser.close();
        fs.rmSync(dir,{force:true,recursive:true});
    }
})().catch(e=>{console.error(e);process.exitCode=1;});
