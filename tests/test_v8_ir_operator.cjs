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

const jinja = "{% if messages %}\n{{ '<tag>' }}\n</script><b>source</b>{% endif %}\n";

function fixture(dir) {
    const write = (name, obj) => {
        const file = path.join(dir, name + '.json');
        fs.writeFileSync(file, JSON.stringify(obj));
        return file;
    };
    const size = 65537;
    const pieces = Array.from({length:size}, (_,id)=>Buffer.from((['<bos>', '東京'][id] || 'piece'+id)+'\0'));
    const offsets = Buffer.alloc(size*4);
    let cursor = 0;
    pieces.forEach((piece,id)=>{ offsets.writeUInt32LE(cursor,4*id); cursor+=piece.length; });
    fs.writeFileSync(path.join(dir,'weights.bump'), Buffer.concat([offsets,...pieces]));
    fs.writeFileSync(path.join(dir,'model_v8.c'), [
        'ck_tokenizer_create(CK_TOKENIZER_SPM);', 'tok->config.spm_mode = CK_SPM_MODE_LLAMA;',
        'ck_tokenizer_encode();', 'ck_tokenizer_decode();'
    ].join('\n'));
    const manifest = write('weights_manifest', {
        entries:[{name:'vocab_offsets',dtype:'i32',file_offset:0,size:offsets.length},
                 {name:'vocab_strings',dtype:'u8',file_offset:offsets.length,size:cursor}],
        tokenizer_contract:{tokenizer_type:'sentencepiece', source:'fixture'},
        vocab_size:size, num_merges:0, special_tokens:{bos_token_id:0, add_bos_token:true}
    });
    fs.writeFileSync(path.join(dir,'chat_template.jinja'), jinja);
    write('tokenizer_examples', {
        manifest_sha256:require('node:crypto').createHash('sha256').update(fs.readFileSync(manifest)).digest('hex'),
        rows:[{id:0,piece:'<bos>'},{id:1,piece:'東京'}],
        samples:[{text:'東京',ids:[0,1],decoded:'<bos>東京'},{text:'東京',ids:[1],decoded:'東京'}]
    });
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
    if (synthetic) {
        await page.locator('.tabs [data-tab=data-pipeline]').click();
        assert.match(await page.locator('#dpBundle').innerText(), /SentencePiece/);
        assert.match(await page.locator('#dpBundle').innerText(), /score-based merging/);
        assert.equal(await page.locator('#dpBundle details a').count(), 3);
        await page.locator('#tokenLineageLast').click();
        assert.equal(await page.locator('#tokenLineageTableBody tr:last-child td:first-child').innerText(), '65536');
        await page.locator('#tokenLineageSearch').fill('#1');
        assert.deepEqual(await page.locator('#tokenLineageTableBody td').allTextContents(),
            ['1','東京','6','e6 9d b1 e4 ba ac']);
        await page.locator('#tokenLineageSearch').fill('piece60001');
        assert.equal(await page.locator('#tokenLineageTableBody td:first-child').innerText(), '60001');
        assert.equal(await page.locator('#dpJinja').textContent(), jinja);
        assert.equal(await page.locator('#dpJinja b').count(), 0);
        assert.equal(await page.locator('#dpModelTokenizerBanner:visible').count(), 0);
        assert.match(await page.locator('#dpComparison').innerText(), /Decoded with BOS/);
        await page.locator('#dpExamples select').selectOption({index:1});
        assert.match(await page.locator('#dpComparison').innerText(), /Exact roundtrip/);
        assert.equal(await page.locator('#dpExamples small').innerText(), '#1');
        await page.locator('.tabs [data-tab=kernels]').click();
    }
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
    if (synthetic) {
        await page.locator('.tabs [data-tab=components]').click();
        assert.equal(await page.locator('#declaredCircuit').count(),0);
        assert.equal(await page.evaluate(()=>getEmbeddedFiles().component_inventory.catalog.length),0);
        assert.match(await page.locator('#modelComposition').innerText(),/State fixture/);
        assert.equal(await page.locator('#componentOperationSelect option:checked').innerText(),'lowered_prefill_call.json');
        await page.selectOption('#modeSelect','decode');
        await page.waitForFunction(()=>document.querySelector('#componentOperationSelect option:checked')?.text === 'lowered_decode_call.json',null,{timeout:4000});
        const out = path.join(path.dirname(file),'gallery');
        execFileSync(python,['version/v8/tools/ir_gallery.py','--root',path.dirname(file),'--out',out]);
        await page.goto(pathToFileURL(path.join(out,'templates.html')).href+'#circuit=0');
        const directory = 'version/v8/circuits';
        const sources = fs.readdirSync(directory).filter(name=>name.endsWith('.json')).sort();
        const chooser = page.locator('#declaredCircuit');
        assert.equal(await chooser.locator('option').count(),sources.length+1);
        for (const [i,file] of sources.entries()) {
            const source = JSON.parse(fs.readFileSync(path.join(directory,file)));
            await chooser.selectOption(String(i));
            const description = await page.locator('#declaredStructure').innerText();
            const blocks = source.sequence || Object.keys(source.block_types || source.components || {});
            assert.ok(description.includes(source.family), file);
            if (source.extends) assert.ok(description.includes(source.extends),file);
            assert.equal(await page.locator('#declaredStructure details').count(),blocks.length,file);
            for (const block of blocks) assert.ok(description.includes(block),file+block);
            assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth),file);
        }
        await page.fill('#componentsSearch','branch_spatial_merge');
        assert.ok((await chooser.textContent()).includes('qwen3_vl_vision'));
    }
    assert.deepEqual(errors,[]);
    await page.close();
}

async function checkStandalone(browser, dir, training) {
    fs.mkdirSync(dir);
    const write = (name, data) => fs.writeFileSync(path.join(dir,name+'.json'),JSON.stringify(data));
    const operations = [{idx:0,op:'conv1d',layer:0,section:'body',function:'conv1d',args:[]}];
    if (training) {
        write('train_exec_plan',{schema:'ck.train.exec.v1',ops:operations});
    } else {
        const common = {mode:'prefill',config:{model:'acoustic'},memory:{activations:{buffers:[]}}};
        write('call',{...common,format:'lowered-ir-v3',entry:{},operations});
        write('layout',{...common,format:'memory-layout-v7'});
    }
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror',e=>errors.push(e.message));
    await page.route(/^https?:/,route=>route.abort());
    await page.goto(pathToFileURL(generate(dir)).href + '#tab=kernels');
    await page.locator('#kernels').waitFor({state:'visible', timeout:4000});
    if (training) assert.ok(await page.locator('.tabs [data-tab=training]').isVisible());
    await page.locator('.tabs [data-tab=kernels]').click();
    assert.match(await page.locator('#flowInspector').innerText(),training ? /Training plan/ : /acoustic.*prefill/s);
    assert.equal(await page.locator('#kernelFlow .kernel-node').count(),1);
    assert.deepEqual(errors,[]);
    await page.close();
}

(async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(),'cke-ir-flow-'));
    const browser = await chromium.launch({executablePath:process.env.CHROME || 'google-chrome'});
    try {
        await check(browser,fixture(dir),true);
        for (const training of [false,true])
            await checkStandalone(browser,path.join(dir,training?'train':'checked'),training);
        for (const file of process.argv.slice(2)) await check(browser,file,false);
    } finally {
        await browser.close();
        fs.rmSync(dir,{force:true,recursive:true});
    }
})().catch(e=>{console.error(e);process.exitCode=1;});
