#!/usr/bin/env python3
"""Reject ellipsis literals unless they declare a wait or explain why they are static text."""
from __future__ import annotations

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess

WAIT = re.compile(r'…|&hellip;|\.{3}')
LEGACY = re.compile(r'\b(?:ed-spin|sb-spin)\b|\bdata-progress-clock\b')

# The AST enumerates every literal, then follows labels through wrappers into the renderer.
# Exceptions belong only to ordinary string literals, so no template can hide a later wait.
JS_SCAN = r"""
const fs=require('node:fs');
const acorn=require('internal/deps/acorn/acorn/dist/acorn');
const sources=JSON.parse(fs.readFileSync(0,'utf8')), problems=[];
const ellipsis=/…|&hellip;|\.{3}/, legacy=/\b(?:ed-spin|sb-spin)\b|\bdata-progress-clock\b/;
const edges=new Map(), scopes=new WeakMap(), roots=[], literals=[], exports=new Map(), calls=[], parameters=new Map(), callers=new Map();
const values=new Map(), members=new Map(), exportedObjects=new Map(), mutations=[], stateAccessors=new Map(), owners=new Map(), arrayCallbacks=new Map(), containerReads=new Map();
const property=n=>n.computed?(n.property.type==='Literal'?String(n.property.value):null):n.property.name;
const projections=new Map();
const project=(base,path=[])=>{
  if(!base||!path.length)return base;
  if(base.waitBase){path=[...base.waitPath,...path];base=base.waitBase;}
  if(!projections.has(base))projections.set(base,new Map());
  const key=JSON.stringify(path), map=projections.get(base);
  if(!map.has(key))map.set(key,{waitBase:base,waitPath:path});
  return map.get(key);
};
const memberPath=n=>{
  const parts=[];let base=n;
  while(base?.type==='MemberExpression'){parts.unshift(property(base));base=base.object;}
  return base?.type==='Identifier'?{binding:binding(scopes.get(base),base.name),key:JSON.stringify(parts)}:null;
};
const add=(map,key,value)=>{if(!map.has(key))map.set(key,new Set());map.get(key).add(value);};
// A null step denotes an unknown key, distinct from every literal property name.
const write=(target,value,tail=[])=>{
  const path=memberPath(target);if(!path?.binding)return;
  const key=JSON.stringify([...JSON.parse(path.key),...tail]);
  if(!members.has(path.binding))members.set(path.binding,new Map());
  add(members.get(path.binding),key,value);mutations.push([path.binding,key,value]);
};
const link=(a,b)=>{if(a&&b){if(!edges.has(a))edges.set(a,new Set());edges.get(a).add(b);}};
const scope=(parent,kind='block')=>({parent,kind,bindings:new Map()});
const binding=(s,name,declare=false)=>{
  if(declare){if(!s.bindings.has(name))s.bindings.set(name,{});return s.bindings.get(name);}
  for(let p=s;p;p=p.parent)if(p.bindings.has(name))return p.bindings.get(name);
  return null;
};
const childCache=new WeakMap();
const children=n=>{
  if(!childCache.has(n))childCache.set(n,Object.entries(n).filter(([k])=>!['loc','start','end','range','waitReturns','waitCall'].includes(k))
    .flatMap(([,v])=>Array.isArray(v)?v:v&&typeof v==='object'?[v]:[]).filter(x=>x?.type));
  return childCache.get(n);
};
const fnType=n=>['FunctionDeclaration','FunctionExpression','ArrowFunctionExpression'].includes(n?.type);
// CSS comments are not labels. Keep quoted content intact, including a quoted
// comment opener, so generated text still has to carry its wait clock.
const cssLiterals=new WeakMap();
const cssText=(text,state)=>{
  let out='';
  for(let i=0;i<text.length;i++){
    const c=text[i],next=text[i+1];
    if(state.comment){if(c==='*'&&next==='/'){state.comment=false;i++;}continue;}
    if(state.quote){out+=c;if(c==='\\'&&next!==undefined){out+=next;i++;}
      else if(c===state.quote)state.quote=null;continue;}
    if(c==='/'&&next==='*'){state.comment=true;i++;continue;}
    if(c==='"'||c==="'")state.quote=c;
    out+=c;
  }
  return out;
};
for(const [name,source] of Object.entries(sources)) {
  const comments=[];let ast;
  try{ast=acorn.parse(source,{ecmaVersion:'latest',sourceType:'module',locations:true,onComment:comments});}
  catch(error){problems.push(`${name}:${error.loc?.line||1}: JavaScript could not be scanned: ${error.message}`);continue;}
  const exempt=n=>n.type==='Literal'&&comments.some(c=>c.type==='Block'&&/^\s*not a wait:\s+\S/.test(c.value)
    &&c.end<=n.start&&!source.slice(c.end,n.start).trim());
  const register=(n,s,owner=null,declarationKind=null)=>{
    if(n.type==='CallExpression'&&n.callee.type==='MemberExpression'&&!n.callee.computed
      &&n.callee.object.type==='Identifier'&&n.callee.object.name==='Panes'
      &&n.callee.property.name==='injectCss'){
      const css=n.arguments[1],state={comment:false,quote:null};
      if(css?.type==='Literal'&&typeof css.value==='string')cssLiterals.set(css,cssText(css.value,state));
      if(css?.type==='TemplateLiteral')for(let i=0;i<css.quasis.length;i++){
        const part=css.quasis[i];
        cssLiterals.set(part,cssText(part.value.cooked??part.value.raw,state));
        const value=css.expressions[i];
        const number=value?.type==='Literal'&&typeof value.value==='number';
        // An arbitrary interpolation can close a comment or open a quote.
        // Once its lexical effect is unknown, retain every later character.
        if(value&&!number){state.comment=false;state.quote='unknown';}
      }
    }
    if(['BlockStatement','ForStatement','ForOfStatement','ForInStatement','SwitchStatement','CatchClause'].includes(n.type))s=scope(s);
    scopes.set(n,s);
    if(fnType(n)){
      const own=scope(s,'function');own.fn=n;n.waitReturns=[];
      if(n.id){const b=binding(n.type==='FunctionDeclaration'?s:own,n.id.name,true);link(b,n);add(values,b,n);}
      n.params.forEach((p,i)=>{if(p.type==='Identifier')parameters.set(binding(own,p.name,true),{fn:n,index:i});});
      for(const c of children(n))register(c,own,n);
      if(n.type==='ArrowFunctionExpression'&&n.body.type!=='BlockStatement')n.waitReturns.push(n.body);
      return;
    }
    if(n.type==='VariableDeclaration'){
      for(const c of n.declarations)register(c,s,owner,n.kind);
      return;
    }
    if(n.type==='CatchClause'&&n.param?.type==='Identifier')binding(s,n.param.name,true);
    if(n.type==='VariableDeclarator'&&n.id.type==='Identifier'){
      let declared=s;
      if(declarationKind==='var')while(declared.parent&&declared.kind!=='function')declared=declared.parent;
      const b=binding(declared,n.id.name,true);link(b,n.init);add(values,b,n.init);
      if(fnType(n.init)&&comments.some(c=>c.type==='Block'&&c.value.trim()==='wait state accessor'
        &&c.end<=n.start&&!source.slice(c.end,n.start).trim()))stateAccessors.set(n.init,new Map());
    }
    if(n.type==='VariableDeclarator'&&n.id.type==='ObjectPattern'){
      for(const p of n.id.properties)if(p.type==='Property'&&p.value.type==='Identifier'){
        const b=binding(s,p.value.name,true);
        const member={type:'MemberExpression',object:n.init,computed:true,property:{type:'Literal',value:p.key.name||p.key.value}};
        scopes.set(member,s);add(values,b,member);link(b,member);link(member,project(n.init,[property(member)]));
      }
    }
    if(n.type==='ReturnStatement'&&owner)owner.waitReturns.push(n.argument);
    if(n.type==='Literal'&&typeof n.value==='string')literals.push({node:n,text:cssLiterals.get(n)??n.value,name,line:n.loc.start.line,exempt:exempt(n)});
    if(n.type==='TemplateElement')literals.push({node:n,text:cssLiterals.get(n)??n.value.cooked??n.value.raw,name,line:n.loc.start.line,exempt:false});
    for(const c of children(n))register(c,s,owner);
  };
  register(ast,scope(null,'module'));
  const connect=n=>{
    const s=scopes.get(n);
    if(n.type==='Identifier')link(n,binding(s,n.name));
    else if(fnType(n)){for(const r of n.waitReturns)link(n,r);}
    else if(n.type==='MemberExpression')link(n,project(n.object,[property(n)]));
    else for(const c of children(n))if(!fnType(c))link(n,c);
    if(n.type==='AssignmentExpression'){
      if(n.left.type==='ObjectPattern')for(const p of n.left.properties)if(p.type==='Property'&&p.value.type==='Identifier'){
        const b=binding(s,p.value.name);
        const member={type:'MemberExpression',object:n.right,computed:true,property:{type:'Literal',value:p.key.name||p.key.value}};
        scopes.set(member,s);add(values,b,member);link(b,member);link(member,project(n.right,[property(member)]));
      }
      if(n.left.type==='Identifier')link(binding(s,n.left.name),n.right);
      const left=n.left;
      if(left.type==='MemberExpression')write(left,n.right);
      if(left.type==='Identifier')add(values,binding(s,left.name),n.right);
      if(left.type==='MemberExpression'&&left.object.type==='Identifier'){
        const b=binding(s,left.object.name),key=property(left);
        if(!b&&key!=null&&!['window','globalThis'].includes(left.object.name))add(exports,left.object.name+'.'+key,n.right);
      }
      if(left.type==='MemberExpression'&&left.object.type==='Identifier'&&['window','globalThis'].includes(left.object.name)){
        const object=left.computed?left.property.value:left.property.name;
        add(exportedObjects,object,n.right);
      }
    }
    if(n.type==='CallExpression'){
      for(let owner=s;owner;owner=owner.parent)if(owner.fn){owners.set(n,owner.fn);break;}
      const c=n.callee,member=c?.type==='MemberExpression',key=member?(c.computed?c.property.value:c.property.name):c?.name;
      const obj=member?c.object:null;
      const elapsed=member&&((obj.type==='Identifier'&&obj.name==='KElapsed')||(obj.type==='MemberExpression'&&obj.property.name==='KElapsed'));
      const method=elapsed?key:name==='elapsed.js'&&c?.type==='Identifier'?key:null;
      const flag=method==='show'?2:1,label=method==='show'?1:method==='loading'?2:0,busy=n.arguments[flag];
      const explicit=busy&&!(busy.type==='Literal'&&(busy.value===false||busy.value===null))&&!(busy.type==='Identifier'&&busy.name==='undefined');
      if(['wait','show','message','loading','status'].includes(method)&&(['wait','status'].includes(method)||explicit))roots.push(n.arguments[label]);
      if(member&&['set','add','push','unshift'].includes(key)) {
        const entry=key==='set'&&n.arguments[0]?.type==='Literal'?String(n.arguments[0].value):null;
        for(const value of key==='set'?n.arguments.slice(1,2):n.arguments)write(obj,value,[entry]);
      }
      if(member&&obj.type==='Identifier'&&obj.name==='Object'&&key==='assign'&&n.arguments[0]?.type==='Identifier'){
        const b=binding(s,n.arguments[0].name);
        for(const value of n.arguments.slice(1)){link(b,value);add(values,b,value);}
      }
      // Bare names belong to this module. Cross-module calls need an explicit window object export.
      if(!elapsed && !(name==='elapsed.js' && method)){
        calls.push(n);
        // An opaque method such as text.replace() still reads its receiver.
        // A resolved local method replaces this edge with its exact return summary below.
        if(member&&key==='get'){
          edges.delete(n);
          const entry=n.arguments[0]?.type==='Literal'?String(n.arguments[0].value):null;
          containerReads.set(n,project(obj,[entry]));
          link(n,containerReads.get(n));
        }else if(member)link(n,obj);
        // Array callbacks receive the receiver's elements, not every function with the callback's name.
        if(member&&['map','forEach','filter','find','some','every','flatMap'].includes(key)){
          arrayCallbacks.set(n,obj);
        }
      }
    }
    for(const c of children(n))connect(c);
  };
  connect(ast);
}
const targets=new Map();
const resolve=(n,key=null,seen=new Map())=>{
  if(!n)return [];
  if(!seen.has(n))seen.set(n,new Set());
  if(seen.get(n).has(key))return [];seen.get(n).add(key);
  const more=ns=>[...ns].flatMap(v=>resolve(v,key,seen));
  if(fnType(n))return key==null?[n]:[];
  if(n.type==='Identifier'){
    const b=binding(scopes.get(n),n.name);
    if(b)return resolve(b,key,seen);
    return key==null?[]:[...exports.get(n.name+'.'+key)||[],...more(exportedObjects.get(n.name)||[])];
  }
  if(!n.type){
    const param=parameters.get(n),actual=param?[...(callers.get(param.fn)||[])].map(c=>c.arguments[param.index]):[];
    return [...(key==null?[]:members.get(n)?.get(JSON.stringify([key]))||[]),...more(values.get(n)||[]),...more(actual)];
  }
  if(n.type==='MemberExpression'){
    if(n.object?.type==='Identifier'&&['window','globalThis'].includes(n.object.name))
      return key==null?[...exports.get(property(n))||[],...more(exportedObjects.get(property(n))||[])]:more(exportedObjects.get(property(n))||[]);
    const path=memberPath(n);
    const exact=path?.binding?members.get(path.binding)?.get(path.key):null;
    return [...more(exact||[]),...resolve(n.object,property(n),seen).flatMap(v=>resolve(v,key,seen))];
  }
  if(n.type==='ObjectExpression'&&key!=null)return n.properties.filter(p=>p.type==='Property'&&!p.computed&&(p.key.name||p.key.value)===key).map(p=>p.value);
  if(n.type==='LogicalExpression')return more([n.left,n.right]);
  if(n.type==='ConditionalExpression')return more([n.consequent,n.alternate]);
  if(n.type==='CallExpression'){
    if(n.callee.type==='MemberExpression'&&n.callee.object.name==='Object'&&['assign','freeze'].includes(property(n.callee)))return more(n.arguments);
    if(key!=null)return more([...(targets.get(n)||[])].flatMap(fn=>fn.waitReturns));
  }
  return [];
};
let linked=true;
while(linked){
  linked=false;
  for(const call of calls)for(const value of resolve(call.callee))for(const fn of resolve(value)){
    if(!targets.has(call))targets.set(call,new Set());
    if(targets.get(call).has(fn))continue;
    targets.get(call).add(fn);add(callers,fn,call);linked=true;
    // A return value depends only on the arguments used by that call.
    edges.delete(call);
  }
}
// Recursive calls cannot establish a finite field path. Use only nonrecursive return proofs;
// otherwise a parentElement walk or recursive state helper invents unbounded symbolic paths.
// Each library-invoked callback gets its own actual argument. Its collection
// must not leak into a separate ordinary call to the same helper.
for(const [call,obj]of arrayCallbacks)for(const fn of resolve(call.arguments[0]))if(fnType(fn)){
  const invoke={type:'CallExpression',arguments:[project(obj,[null])]};
  targets.set(invoke,new Set([fn]));add(callers,fn,invoke);
  if(owners.has(call))owners.set(invoke,owners.get(call));
}
const graph=new Map();
for(const [call,fns] of targets)for(const fn of fns)if(owners.has(call))add(graph,owners.get(call),fn);
let serial=0,group=0;
const indices=new Map(),low=new Map(),stack=[],onStack=new Set(),groups=new Map();
const visit=fn=>{
  indices.set(fn,serial);low.set(fn,serial++);stack.push(fn);onStack.add(fn);
  for(const next of graph.get(fn)||[]){
    if(!indices.has(next)){visit(next);low.set(fn,Math.min(low.get(fn),low.get(next)));}
    else if(onStack.has(next))low.set(fn,Math.min(low.get(fn),indices.get(next)));
  }
  if(low.get(fn)===indices.get(fn)){
    let next;do{next=stack.pop();onStack.delete(next);groups.set(next,group);}while(next!==fn);group++;
  }
};
for(const fn of graph.keys())if(!indices.has(fn))visit(fn);
const recursive=(call,fn)=>owners.has(call)&&groups.get(owners.get(call))===groups.get(fn);
// Literal accessor keys stay distinct. A dynamic lookup can read any declared entry.
const accessorKey=call=>call.arguments.every(a=>a.type==='Literal'&&!a.regex)
  ?JSON.stringify(call.arguments.map(a=>a.value)):null;
// Only explicitly declared accessors share writes between calls, and only for the same field.
for(const [b,key,value]of mutations){
  const param=parameters.get(b);
  if(param)for(const call of callers.get(param.fn)||[]){
    const arg=call.arguments[param.index];
    const path=arg?.type==='Identifier'?{binding:binding(scopes.get(arg),arg.name),key:'[]'}:arg?.type==='MemberExpression'?memberPath(arg):null;
    if(!path?.binding||![...(values.get(path.binding)||[])].some(n=>n?.type==='ObjectExpression'))continue;
    // Summarize the write at this call, so another call cannot supply its value.
    const fn={type:'FunctionExpression',waitReturns:[value],waitParameterOwner:param.fn};
    const write={type:'CallExpression',arguments:call.arguments};
    targets.set(write,new Set([fn]));callers.set(fn,new Set([write]));
    if(!members.has(path.binding))members.set(path.binding,new Map());
    add(members.get(path.binding),JSON.stringify([...JSON.parse(path.key),...JSON.parse(key)]),write);
  }
  for(const init of values.get(b)||[])for(const fn of targets.get(init)||[]){
    const states=stateAccessors.get(fn);if(!states)continue;
    const id=accessorKey(init);if(!states.has(id))states.set(id,{});
    const state=states.get(id);
    if(!members.has(state))members.set(state,new Map());add(members.get(state),key,value);
  }
}
// Summaries keep parameters symbolic. Each call substitutes only its own arguments,
// so two calls to the same escaping helper cannot make each other's labels into waits.
const summaries=new Map([...callers.keys()].map(fn=>[fn,new Set()]));
const ancestry=new Map([...callers.keys()].map(fn=>[fn,new Set([fn])]));
let currentSummary=null;
const summaryFor=(fn,path)=>{
  const key=project(fn,path);
  // A cyclic global state reference cannot prove an ever-deeper field read.
  if(path.length&&ancestry.get(currentSummary)?.has(fn))return [];
  if(!summaries.has(key)){
    summaries.set(key,new Set());ancestry.set(key,new Set([...(ancestry.get(currentSummary)||[]),fn]));
  }
  return summaries.get(key);
};
// Follow aliases without revisiting a binding until a concrete field has consumed part of the path.
// A DOM walk such as node = node.parentElement must not invent infinitely many property paths.
const selected= (base,path,seen=new Set())=>{
  if(!base||seen.has(base))return [];
  seen=new Set(seen);seen.add(base);
  if(parameters.has(base)||base.type==='CallExpression')return [project(base,path)];
  if(base.type==='Identifier')return selected(binding(scopes.get(base),base.name),path,seen);
  if(base.type==='MemberExpression')return selected(base.object,[property(base),...path],seen);
  const result=[];
  if(!base.type){
    for(const value of new Set([...(values.get(base)||[]),...(edges.get(base)||[])]))result.push(...selected(value,path,seen));
    for(const [key,entries] of members.get(base)||[]){
      const parts=JSON.parse(key);
      // An unknown read may select any entry. An unknown write does not
      // prove a named property such as items.note or items.length was read.
      if(parts.slice(0,Math.min(parts.length,path.length)).every((p,i)=>path[i]==null||p===path[i]))
        for(const value of entries)result.push(project(value,path.slice(parts.length)));
    }
  }else if(base.type==='ObjectExpression'){
    for(const p of base.properties)if(p.type==='Property'&&(path[0]==null||(p.key.name??String(p.key.value))===path[0]))result.push(project(p.value,path.slice(1)));
  }else if(base.type==='ArrayExpression'){
    if(path[0]==null)for(const value of base.elements)result.push(project(value,path.slice(1)));
    else if(/^(0|[1-9][0-9]*)$/.test(path[0]))result.push(project(base.elements[Number(path[0])],path.slice(1)));
  }else{
    // A comparison or a formatted string has no object fields. Only expressions
    // that return an operand can preserve a requested field path.
    const operands=base.type==='LogicalExpression'?[base.left,base.right]
      :base.type==='ConditionalExpression'?[base.consequent,base.alternate]
      :base.type==='SequenceExpression'?[base.expressions.at(-1)]
      :base.type==='AssignmentExpression'?[base.right]
      :base.type==='AwaitExpression'?[base.argument]
      :base.type==='ChainExpression'?[base.expression]:[];
    for(const operand of operands)result.push(...selected(operand,path,seen));
  }
  return result;
};
const selections=new Map();
const dependencies=inputs=>{
  const seen=new Set(), result=new Set(), pending=[...inputs].map(n=>[n,new Set()]);
  while(pending.length){
    const [n,ancestors]=pending.pop();if(!n||seen.has(n))continue;seen.add(n);
    const base=n.waitBase||n,path=n.waitPath||[];
    // A repeated call result or callback parameter cannot prove an ever-deeper
    // field through a cyclic alias. Other reads and call sites stay independent.
    const identity=parameters.has(base)||targets.has(base)||containerReads.has(base)?base:null;
    if(identity&&ancestors.has(identity))continue;
    const route=new Set(ancestors);if(identity)route.add(identity);
    const queue=value=>{if(value)pending.push([value,route]);};
    if(parameters.has(base)){
      result.add(n);continue;
    }
    if(containerReads.has(base)&&!targets.has(base)){
      queue(project(containerReads.get(base),path));continue;
    }
    // A function value is not its return value until a real call invokes it.
    if(fnType(base))continue;
    if(path.length&&base.type!=='CallExpression'){
      if(!selections.has(n))selections.set(n,selected(base,path));
      selections.get(n).forEach(queue);continue;
    }
    if(n.type==='Literal'||n.type==='TemplateElement'){
      if(ellipsis.test(n.type==='Literal'?n.value:n.value.cooked??n.value.raw))result.add(n);
      continue;
    }
    if(targets.has(base)){
      for(const fn of targets.get(base)){
        if(recursive(base,fn))continue;
        if(stateAccessors.has(fn)){
          const states=stateAccessors.get(fn),id=accessorKey(base);
          for(const [key,state] of states)if(id==null||key==null||id===key)queue(project(state,path));
          continue;
        }
        for(const dep of summaryFor(fn,path)){
          const param=parameters.get(dep.waitBase||dep);
          queue(param?.fn===(fn.waitParameterOwner||fn)?project(base.arguments[param.index],dep.waitPath||[]):dep);
        }
      }
    }else{
      for(const c of edges.get(n)||[])queue(c);
      if(!n.type)for(const entries of members.get(n)?.values()||[])entries.forEach(queue);
    }
  }
  return result;
};
const rootDependencies=()=>{
  const reached=new Set(), pending=[...dependencies(roots)].map(n=>[n,new Set()]);
  while(pending.length){
    const [n,ancestors]=pending.pop();if(reached.has(n))continue;reached.add(n);
    const param=parameters.get(n.waitBase||n);
    // A wait rooted inside a helper applies to every real caller of that helper.
    // A cyclic parameter route cannot prove an ever-deeper object field.
    if(param&&!ancestors.has(n.waitBase||n))for(const call of callers.get(param.fn)||[])
      if(!recursive(call,param.fn)){
        const route=new Set(ancestors);route.add(n.waitBase||n);
        for(const dep of dependencies([project(call.arguments[param.index],n.waitPath||[])]))pending.push([dep,route]);
      }
  }
  return reached;
};
let changed=true,reached;
rootDependencies();
while(changed){
  changed=false;
  const size=summaries.size;
  for(const [key,summary] of summaries){
    currentSummary=key;
    for(const dep of dependencies((key.waitBase||key).waitReturns.map(r=>project(r,key.waitPath||[]))))
      if(!summary.has(dep)){summary.add(dep);changed=true;}
  }
  currentSummary=null;reached=rootDependencies();
  if(summaries.size!==size)changed=true;
}
for(const l of literals){
  if(legacy.test(l.text)&&l.name!=='elapsed.js')problems.push(`${l.name}:${l.line}: legacy progress markup must use KElapsed.wait()`);
  if(ellipsis.test(l.text)&&!l.exempt&&!reached.has(l.node))problems.push(`${l.name}:${l.line}: ellipsis label must use KElapsed.wait() or say why it is not a wait: ${l.text.trim().replace(/\n/g,' ').slice(0,100)}`);
}
process.stdout.write(JSON.stringify([...new Set(problems)]));
"""


def scan_sources(sources: dict[str, str]) -> list[str]:
    if not sources:
        return []
    result = subprocess.run(['node', '--expose-internals', '-e', JS_SCAN], input=json.dumps(sources),
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('The wait scan needs Node with embedded Acorn: ' + result.stderr)
    return json.loads(result.stdout)


def violations(source: str, name: str = '<input>') -> list[str]:
    return scan_sources({name: source})


class PageWaits(HTMLParser):
    def __init__(self, name):
        super().__init__(); self.name = name; self.hidden = None; self.problems = []; self.exempt = False

    def handle_comment(self, data):
        self.exempt = data.strip().startswith('not a wait: ')

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.hidden = 'json' if tag == 'script' and dict(attrs).get('type') in ('application/json', 'application/ld+json') else tag
        if any(LEGACY.search(value or '') for key, value in attrs if key in ('class', 'data-progress-clock')):
            self.problems.append(f'{self.name}:{self.getpos()[0]}: legacy progress markup must use KElapsed.wait()')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self.hidden = None

    def handle_data(self, data):
        if self.hidden in ('script', 'json'):
            code = '(' + data + ')' if self.hidden == 'json' else data
            for problem in violations(code, self.name):
                filename, line, detail = problem.split(':', 2)
                self.problems.append(f'{filename}:{int(line) + self.getpos()[0] - 1}:{detail}')
        elif not self.hidden and WAIT.search(data) and not self.exempt:
            self.problems.append(f'{self.name}:{self.getpos()[0]}: visible wait must use KElapsed.wait(): {data.strip()[:100]}')
        self.exempt = False


def check(root: Path) -> list[str]:
    problems, sources = [], {}
    for path in sorted(root.rglob('*')):
        if any(p in ('vendor', 'data', 'reports') for p in path.relative_to(root).parts):
            continue
        name = str(path.relative_to(root))
        if path.suffix == '.html':
            parser = PageWaits(name); parser.feed(path.read_text()); problems.extend(parser.problems)
        elif path.suffix == '.js':
            sources[name] = path.read_text()
    return problems + scan_sources(sources)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=Path(__file__).resolve().parents[1] / 'webui')
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error('the web UI directory does not exist')
    problems = check(args.root)
    for problem in problems:
        print(problem)
    if not problems:
        print('Every visible wait uses the shared renderer.')
    return bool(problems)


if __name__ == '__main__':
    raise SystemExit(main())
