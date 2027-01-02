//! Propagate a single, immutable resource through calls. Never clone a function.
use super::*;
use crate::{AddressSpace, GlobalVariable, Type, UniqueArena};
use alloc::vec;

#[derive(Clone, PartialEq, Eq)]
struct UniformPath {
    global: Handle<GlobalVariable>,
    path: Vec<u32>,
}

#[derive(Clone, PartialEq, Eq)]
enum Origin {
    Uniform(UniformPath),
    Keep,
}

#[derive(Clone, Copy, Default)]
struct ExprUses {
    chain: usize,
    value: usize,
}

type Args = Vec<Origin>;

fn is_aggregate(types: &UniqueArena<Type>, ty: Handle<Type>) -> bool {
    matches!(
        types[ty].inner,
        TypeInner::Struct { .. } | TypeInner::Array { .. }
    )
}

fn collect_reachable_aggregates(
    types: &UniqueArena<Type>,
    ty: Handle<Type>,
    out: &mut HashSet<Handle<Type>>,
) {
    if !is_aggregate(types, ty) || !out.insert(ty) {
        return;
    }
    match types[ty].inner {
        TypeInner::Struct { ref members, .. } => {
            for member in members {
                collect_reachable_aggregates(types, member.ty, out);
            }
        }
        TypeInner::Array { base, .. } => {
            collect_reachable_aggregates(types, base, out);
        }
        _ => {}
    }
}

fn uniform_pointer_type(
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
    expressions: &Arena<Expression>,
    ptr: Handle<Expression>,
) -> Option<Handle<Type>> {
    match expressions[ptr] {
        Expression::GlobalVariable(g) if globals[g].space == AddressSpace::Uniform => {
            Some(globals[g].ty)
        }
        Expression::AccessIndex { base, index } => {
            let base_ty = uniform_pointer_type(types, globals, expressions, base)?;
            match types[base_ty].inner {
                TypeInner::Struct { ref members, .. } => {
                    members.get(index as usize).map(|member| member.ty)
                }
                TypeInner::Array { base, .. } => Some(base),
                _ => None,
            }
        }
        Expression::Access { base, .. } => {
            let base_ty = uniform_pointer_type(types, globals, expressions, base)?;
            match types[base_ty].inner {
                TypeInner::Array { base, .. } => Some(base),
                _ => None,
            }
        }
        _ => None,
    }
}

fn uniform_pointer_is_aggregate(
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
    expressions: &Arena<Expression>,
    ptr: Handle<Expression>,
) -> bool {
    uniform_pointer_type(types, globals, expressions, ptr).is_some_and(|ty| is_aggregate(types, ty))
}

fn calls_ref(block: &Block, visit: &mut impl FnMut(Handle<Function>, &[Handle<Expression>])) {
    for s in block.iter() {
        match *s {
            Statement::Call {
                function,
                ref arguments,
                ..
            } => visit(function, arguments),
            Statement::Block(ref b) => calls_ref(b, visit),
            Statement::If {
                ref accept,
                ref reject,
                ..
            } => {
                calls_ref(accept, visit);
                calls_ref(reject, visit);
            }
            Statement::Loop {
                ref body,
                ref continuing,
                ..
            } => {
                calls_ref(body, visit);
                calls_ref(continuing, visit);
            }
            Statement::Switch { ref cases, .. } => {
                for case in cases {
                    calls_ref(&case.body, visit);
                }
            }
            _ => {}
        }
    }
}

fn calls(
    block: &mut Block,
    visit: &mut impl FnMut(Handle<Function>, &mut Vec<Handle<Expression>>),
) {
    for s in block.iter_mut() {
        match *s {
            Statement::Call {
                function,
                ref mut arguments,
                ..
            } => visit(function, arguments),
            Statement::Block(ref mut b) => calls(b, visit),
            Statement::If {
                ref mut accept,
                ref mut reject,
                ..
            } => {
                calls(accept, visit);
                calls(reject, visit);
            }
            Statement::Loop {
                ref mut body,
                ref mut continuing,
                ..
            } => {
                calls(body, visit);
                calls(continuing, visit);
            }
            Statement::Switch { ref mut cases, .. } => {
                for case in cases {
                    calls(&mut case.body, visit);
                }
            }
            _ => {}
        }
    }
}

fn trace_uniform_pointer(
    globals: &Arena<GlobalVariable>,
    expressions: &Arena<Expression>,
    mut ptr: Handle<Expression>,
    rev_path: &mut Vec<u32>,
) -> Option<Handle<GlobalVariable>> {
    loop {
        match expressions[ptr] {
            Expression::GlobalVariable(h) if globals[h].space == AddressSpace::Uniform => {
                return Some(h);
            }
            Expression::AccessIndex { base, index } => {
                rev_path.push(index);
                ptr = base;
            }
            _ => return None,
        }
    }
}

fn resolve_uniform_origin(
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
    f: &Function,
    caller: &[Origin],
    mut expr: Handle<Expression>,
    param_ty: Handle<Type>,
) -> Origin {
    if !is_aggregate(types, param_ty) {
        return Origin::Keep;
    }
    let mut rev_path = Vec::new();
    loop {
        match f.expressions[expr] {
            Expression::AccessIndex { base, index } => {
                rev_path.push(index);
                expr = base;
            }
            Expression::Load { pointer } => {
                let Some(global) =
                    trace_uniform_pointer(globals, &f.expressions, pointer, &mut rev_path)
                else {
                    return Origin::Keep;
                };
                rev_path.reverse();
                return Origin::Uniform(UniformPath {
                    global,
                    path: rev_path,
                });
            }
            Expression::FunctionArgument(i) => {
                let Some(&Origin::Uniform(ref base_origin)) = caller.get(i as usize) else {
                    return Origin::Keep;
                };
                let mut path = Vec::with_capacity(base_origin.path.len() + rev_path.len());
                path.extend_from_slice(&base_origin.path);
                path.extend(rev_path.into_iter().rev());
                return Origin::Uniform(UniformPath {
                    global: base_origin.global,
                    path,
                });
            }
            _ => return Origin::Keep,
        }
    }
}

fn add_value_use(uses: &mut [ExprUses], h: Handle<Expression>) {
    uses[h.index()].value += 1;
}

fn count_block_uses(block: &Block, uses: &mut [ExprUses]) {
    for stmt in block.iter() {
        match *stmt {
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
            Statement::Block(ref child) => count_block_uses(child, uses),
            Statement::If {
                condition,
                ref accept,
                ref reject,
            } => {
                add_value_use(uses, condition);
                count_block_uses(accept, uses);
                count_block_uses(reject, uses);
            }
            Statement::Switch {
                selector,
                ref cases,
            } => {
                add_value_use(uses, selector);
                for case in cases {
                    count_block_uses(&case.body, uses);
                }
            }
            Statement::Loop {
                ref body,
                ref continuing,
                break_if,
            } => {
                count_block_uses(body, uses);
                count_block_uses(continuing, uses);
                if let Some(e) = break_if {
                    add_value_use(uses, e);
                }
            }
            Statement::Return { value } => {
                if let Some(e) = value {
                    add_value_use(uses, e);
                }
            }
            Statement::Store { pointer, value } => {
                add_value_use(uses, pointer);
                add_value_use(uses, value);
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                add_value_use(uses, image);
                add_value_use(uses, coordinate);
                if let Some(e) = array_index {
                    add_value_use(uses, e);
                }
                add_value_use(uses, value);
            }
            Statement::Atomic {
                pointer,
                value,
                result,
                ref fun,
            } => {
                add_value_use(uses, pointer);
                add_value_use(uses, value);
                if let Some(e) = result {
                    add_value_use(uses, e);
                }
                match *fun {
                    crate::AtomicFunction::Exchange {
                        compare: Some(compare),
                    } => add_value_use(uses, compare),
                    crate::AtomicFunction::Add
                    | crate::AtomicFunction::Subtract
                    | crate::AtomicFunction::And
                    | crate::AtomicFunction::ExclusiveOr
                    | crate::AtomicFunction::InclusiveOr
                    | crate::AtomicFunction::Min
                    | crate::AtomicFunction::Max
                    | crate::AtomicFunction::Exchange { compare: None } => {}
                }
            }
            Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                fun: _,
                value,
            } => {
                add_value_use(uses, image);
                add_value_use(uses, coordinate);
                if let Some(e) = array_index {
                    add_value_use(uses, e);
                }
                add_value_use(uses, value);
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                add_value_use(uses, pointer);
                add_value_use(uses, result);
            }
            Statement::SubgroupBallot { result, predicate } => {
                if let Some(e) = predicate {
                    add_value_use(uses, e);
                }
                add_value_use(uses, result);
            }
            Statement::SubgroupCollectiveOperation {
                op: _,
                collective_op: _,
                argument,
                result,
            } => {
                add_value_use(uses, argument);
                add_value_use(uses, result);
            }
            Statement::SubgroupGather {
                ref mode,
                argument,
                result,
            } => {
                match *mode {
                    crate::GatherMode::BroadcastFirst => {}
                    crate::GatherMode::Broadcast(index)
                    | crate::GatherMode::Shuffle(index)
                    | crate::GatherMode::ShuffleDown(index)
                    | crate::GatherMode::ShuffleUp(index)
                    | crate::GatherMode::ShuffleXor(index)
                    | crate::GatherMode::QuadBroadcast(index) => add_value_use(uses, index),
                    crate::GatherMode::QuadSwap(_) => {}
                }
                add_value_use(uses, argument);
                add_value_use(uses, result);
            }
            Statement::Call {
                function: _,
                ref arguments,
                result,
            } => {
                for &arg in arguments {
                    add_value_use(uses, arg);
                }
                if let Some(e) = result {
                    add_value_use(uses, e);
                }
            }
            Statement::RayQuery { query, ref fun } => {
                add_value_use(uses, query);
                match *fun {
                    crate::RayQueryFunction::Initialize {
                        acceleration_structure,
                        descriptor,
                    } => {
                        add_value_use(uses, acceleration_structure);
                        add_value_use(uses, descriptor);
                    }
                    crate::RayQueryFunction::Proceed { result } => add_value_use(uses, result),
                    crate::RayQueryFunction::GenerateIntersection { hit_t } => {
                        add_value_use(uses, hit_t);
                    }
                    crate::RayQueryFunction::ConfirmIntersection
                    | crate::RayQueryFunction::Terminate => {}
                }
            }
            Statement::CooperativeStore { target, ref data } => {
                add_value_use(uses, target);
                add_value_use(uses, data.pointer);
                add_value_use(uses, data.stride);
            }
            Statement::RayPipelineFunction(ref func) => match *func {
                crate::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                } => {
                    add_value_use(uses, acceleration_structure);
                    add_value_use(uses, descriptor);
                    add_value_use(uses, payload);
                }
            },
        }
    }
}

fn count_expr_uses(f: &Function) -> Vec<ExprUses> {
    let mut uses = vec![ExprUses::default(); f.expressions.len()];
    for (_, expr) in f.expressions.iter() {
        let mut value_use = |h: Handle<Expression>| uses[h.index()].value += 1;
        match *expr {
            Expression::AccessIndex { base, index: _ } => {
                uses[base.index()].chain += 1;
            }
            Expression::Access { base, index } => {
                uses[base.index()].chain += 1;
                uses[index.index()].value += 1;
            }
            Expression::Compose {
                ref components,
                ty: _,
            } => {
                for &c in components {
                    value_use(c);
                }
            }
            Expression::Splat { value, size: _ } => value_use(value),
            Expression::Swizzle {
                vector,
                size: _,
                pattern: _,
            } => value_use(vector),
            Expression::Load { pointer } => value_use(pointer),
            Expression::ImageSample {
                image,
                sampler,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                gather: _,
                clamp_to_edge: _,
            } => {
                value_use(image);
                value_use(sampler);
                value_use(coordinate);
                if let Some(e) = array_index {
                    value_use(e);
                }
                if let Some(e) = offset {
                    value_use(e);
                }
                match level {
                    crate::SampleLevel::Exact(e) | crate::SampleLevel::Bias(e) => value_use(e),
                    crate::SampleLevel::Gradient { x, y } => {
                        value_use(x);
                        value_use(y);
                    }
                    crate::SampleLevel::Auto | crate::SampleLevel::Zero => {}
                }
                if let Some(e) = depth_ref {
                    value_use(e);
                }
            }
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                value_use(image);
                value_use(coordinate);
                if let Some(e) = array_index {
                    value_use(e);
                }
                if let Some(e) = sample {
                    value_use(e);
                }
                if let Some(e) = level {
                    value_use(e);
                }
            }
            Expression::ImageQuery { image, query } => {
                value_use(image);
                match query {
                    crate::ImageQuery::Size { level: Some(e) } => value_use(e),
                    crate::ImageQuery::Size { level: None }
                    | crate::ImageQuery::NumLevels
                    | crate::ImageQuery::NumLayers
                    | crate::ImageQuery::NumSamples => {}
                }
            }
            Expression::Unary { expr, op: _ } => value_use(expr),
            Expression::Binary { left, right, op: _ } => {
                value_use(left);
                value_use(right);
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                value_use(condition);
                value_use(accept);
                value_use(reject);
            }
            Expression::Derivative {
                expr,
                axis: _,
                ctrl: _,
            } => value_use(expr),
            Expression::Relational { argument, fun: _ } => value_use(argument),
            Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                fun: _,
            } => {
                value_use(arg);
                if let Some(e) = arg1 {
                    value_use(e);
                }
                if let Some(e) = arg2 {
                    value_use(e);
                }
                if let Some(e) = arg3 {
                    value_use(e);
                }
            }
            Expression::As {
                expr,
                kind: _,
                convert: _,
            } => value_use(expr),
            Expression::ArrayLength(expr) => value_use(expr),
            Expression::RayQueryGetIntersection {
                query,
                committed: _,
            }
            | Expression::RayQueryVertexPositions {
                query,
                committed: _,
            } => value_use(query),
            Expression::CooperativeLoad { ref data, .. } => {
                value_use(data.pointer);
                value_use(data.stride);
            }
            Expression::CooperativeMultiplyAdd { a, b, c } => {
                value_use(a);
                value_use(b);
                value_use(c);
            }
            Expression::Literal(_)
            | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_)
            | Expression::LocalVariable(_)
            | Expression::CallResult(_)
            | Expression::RayQueryProceedResult
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. } => {}
        }
    }
    for (_, local) in f.local_variables.iter() {
        if let Some(init) = local.init {
            uses[init.index()].value += 1;
        }
    }
    count_block_uses(&f.body, &mut uses);
    uses
}

fn has_sinkable_uniform_load(
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
    f: &Function,
    uses: &[ExprUses],
) -> bool {
    f.expressions.iter().any(|(h, expr)| {
        uses[h.index()].chain > 0
            && matches!(
                *expr,
                Expression::Load { pointer }
                    if uniform_pointer_is_aggregate(types, globals, &f.expressions, pointer)
            )
    })
}

pub(super) fn applicable(m: &Module) -> bool {
    let mut reachable = HashSet::new();
    for (_, g) in m.global_variables.iter() {
        if g.space == AddressSpace::Uniform {
            collect_reachable_aggregates(&m.types, g.ty, &mut reachable);
        }
    }
    if reachable.is_empty() {
        return false;
    }
    if m.functions
        .iter()
        .any(|(_, f)| f.arguments.iter().any(|a| reachable.contains(&a.ty)))
    {
        return true;
    }
    let has_indexed_uniform_load = |f: &Function| {
        f.expressions.iter().any(|(_, expr)| match *expr {
            Expression::AccessIndex { base, .. } | Expression::Access { base, .. } => {
                matches!(
                    f.expressions[base],
                    Expression::Load { pointer }
                        if uniform_pointer_is_aggregate(
                            &m.types,
                            &m.global_variables,
                            &f.expressions,
                            pointer,
                        )
                )
            }
            _ => false,
        })
    };
    m.entry_points
        .iter()
        .any(|ep| has_indexed_uniform_load(&ep.function))
        || m.functions.iter().any(|(_, f)| has_indexed_uniform_load(f))
}

// Functions precede their callers in validated Naga IR.
pub(super) fn lower(m: &mut Module, _info: &ModuleInfo) -> bool {
    // None means unreachable. A reachable function may have no parameters.
    let mut args: Vec<Option<Args>> = vec![None; m.functions.len()];
    let collect = |f: &Function, caller: &[Origin], callees: &mut [Option<Args>]| {
        calls_ref(&f.body, &mut |callee, actual| {
            let callee_fn = &m.functions[callee];
            let sources = actual.iter().zip(&callee_fn.arguments).map(|(&a, param)| {
                resolve_uniform_origin(&m.types, &m.global_variables, f, caller, a, param.ty)
            });
            let known = &mut callees[callee.index()];
            if let Some(origins) = known.as_mut() {
                for (origin, source) in origins.iter_mut().zip(sources) {
                    if *origin != source {
                        *origin = Origin::Keep;
                    }
                }
            } else {
                *known = Some(sources.collect());
            }
        });
    };
    for ep in &m.entry_points {
        collect(&ep.function, &[], &mut args);
    }
    for (h, f) in m.functions.iter().rev() {
        let (callees, from_here) = args.split_at_mut(h.index());
        if let Some(caller) = from_here[0].as_ref() {
            collect(f, caller, callees);
        }
    }
    let types = &m.types;
    let globals = &m.global_variables;
    // Visit callees first. Only eliminate a parameter if every use is a
    // chained access or a call argument already eliminated by its callee.
    let mut changed = false;
    for (h, f) in m.functions.iter_mut() {
        let (callees, from_here) = args.split_at_mut(h.index());
        let Some(origins) = from_here[0].as_mut() else {
            continue;
        };
        remove_arguments(f, callees);
        let uses = count_expr_uses(f);
        for (e, expr) in f.expressions.iter() {
            if let Expression::FunctionArgument(i) = *expr {
                if uses[e.index()].value > 0 {
                    origins[i as usize] = Origin::Keep;
                }
            }
        }
        let eliminates_args = origins.iter().any(|a| matches!(*a, Origin::Uniform(_)));
        if eliminates_args || has_sinkable_uniform_load(types, globals, f, &uses) {
            lower_function(types, globals, f, origins, &uses);
            changed = true;
        }
    }
    for ep in &mut m.entry_points {
        if changed {
            remove_arguments(&mut ep.function, &args);
        }
        let uses = count_expr_uses(&ep.function);
        if has_sinkable_uniform_load(types, globals, &ep.function, &uses) {
            lower_function(types, globals, &mut ep.function, &[], &uses);
            changed = true;
        }
    }
    changed
}

fn unname_uniform_chain(
    expressions: &Arena<Expression>,
    named_expressions: &mut crate::NamedExpressions,
    mut expr: Handle<Expression>,
) {
    loop {
        match expressions[expr] {
            Expression::AccessIndex { base, .. } => {
                named_expressions.shift_remove(&expr);
                expr = base;
            }
            Expression::Load { .. } => {
                named_expressions.shift_remove(&expr);
                break;
            }
            _ => break,
        }
    }
}

fn remove_arguments(f: &mut Function, callees: &[Option<Args>]) {
    calls(&mut f.body, &mut |callee, actual| {
        let Some(origins) = callees[callee.index()].as_ref() else {
            return;
        };
        let mut src = origins.iter();
        actual.retain(|&arg| {
            if !matches!(src.next(), Some(&Origin::Uniform(_))) {
                return true;
            }
            // Let compact discard named uniform snapshots with no users.
            unname_uniform_chain(&f.expressions, &mut f.named_expressions, arg);
            false
        });
    });
}

fn lower_function(
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
    f: &mut Function,
    origins: &[Origin],
    uses: &[ExprUses],
) {
    if !origins.is_empty() {
        let mut args = origins.iter();
        f.arguments
            .retain(|_| !matches!(args.next(), Some(&Origin::Uniform(_))));
    }
    let mut handles = HandleVec::with_capacity(f.expressions.len());
    let mut appended = HandleVec::with_capacity(f.expressions.len());
    let mut old = f.expressions.take();
    let mut pointers: Vec<Option<Handle<Expression>>> = vec![None; old.len()];
    let mut pointer_only = vec![false; old.len()];
    let mut prolog_emits: Vec<(Handle<Expression>, Handle<Expression>, Span)> = Vec::new();
    for (h, mut expr, span) in old.drain() {
        let start = f.expressions.len() as u32;
        let expr_uses = uses[h.index()];
        let mut value = None;
        match expr {
            Expression::FunctionArgument(i) => {
                let i = i as usize;
                if let Some(&Origin::Uniform(ref uniform)) = origins.get(i) {
                    let mut p = f
                        .expressions
                        .append(Expression::GlobalVariable(uniform.global), span);
                    if let Some((&first_idx, rest)) = uniform.path.split_first() {
                        let first = f.expressions.append(
                            Expression::AccessIndex {
                                base: p,
                                index: first_idx,
                            },
                            span,
                        );
                        p = first;
                        for &index in rest {
                            p = f
                                .expressions
                                .append(Expression::AccessIndex { base: p, index }, span);
                        }
                        prolog_emits.push((first, p, span));
                    }
                    pointers[h.index()] = Some(p);
                    pointer_only[h.index()] = true;
                    value = Some(p);
                } else if !origins.is_empty() {
                    let offset = origins[..i]
                        .iter()
                        .filter(|a| matches!(**a, Origin::Uniform(_)))
                        .count();
                    expr = Expression::FunctionArgument((i - offset) as u32);
                }
            }
            Expression::AccessIndex { base, index } if pointers[base.index()].is_some() => {
                let p = f.expressions.append(
                    Expression::AccessIndex {
                        base: pointers[base.index()].unwrap(),
                        index,
                    },
                    span,
                );
                let agg = uniform_pointer_is_aggregate(types, globals, &f.expressions, p);
                if expr_uses.value == 0 && agg {
                    pointers[h.index()] = Some(p);
                    pointer_only[h.index()] = true;
                    value = Some(p);
                } else {
                    if expr_uses.chain > 0 && agg {
                        pointers[h.index()] = Some(p);
                    }
                    value = Some(f.expressions.append(Expression::Load { pointer: p }, span));
                }
            }
            Expression::Access { base, index } if pointers[base.index()].is_some() => {
                let p = f.expressions.append(
                    Expression::Access {
                        base: pointers[base.index()].unwrap(),
                        index: handles[index],
                    },
                    span,
                );
                let agg = uniform_pointer_is_aggregate(types, globals, &f.expressions, p);
                if expr_uses.value == 0 && agg {
                    pointers[h.index()] = Some(p);
                    pointer_only[h.index()] = true;
                    value = Some(p);
                } else {
                    if expr_uses.chain > 0 && agg {
                        pointers[h.index()] = Some(p);
                    }
                    value = Some(f.expressions.append(Expression::Load { pointer: p }, span));
                }
            }
            Expression::Load { pointer }
                if expr_uses.chain > 0
                    && uniform_pointer_is_aggregate(
                        types,
                        globals,
                        &f.expressions,
                        handles[pointer],
                    ) =>
            {
                let p = handles[pointer];
                pointers[h.index()] = Some(p);
                if expr_uses.value == 0 {
                    pointer_only[h.index()] = true;
                    value = Some(p);
                } else {
                    value = Some(f.expressions.append(Expression::Load { pointer: p }, span));
                }
            }
            _ => adjust_expr(&handles, &mut expr),
        }
        let v = value.unwrap_or_else(|| f.expressions.append(expr, span));
        handles.insert(h, v);
        appended.insert(h, start..f.expressions.len() as u32);
    }
    f.named_expressions.retain(|h, _| !pointer_only[h.index()]);
    remap_function(f, &handles, &appended);
    if !prolog_emits.is_empty() {
        let mut prolog = Block::with_capacity(prolog_emits.len());
        for (first, last, span) in prolog_emits {
            prolog.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
        }
        f.body.splice(0..0, prolog);
    }
}

#[cfg(all(test, glsl_out, feature = "wgsl-in"))]
mod tests {
    use super::*;

    fn lower_source(source: &str, ep: &str) -> (Module, ModuleInfo) {
        let m = crate::front::wgsl::parse_str(source).unwrap();
        let i = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&m)
            .unwrap();
        let (module, info) = process_gles_overrides(
            &m,
            &i,
            Some((ir::ShaderStage::Fragment, ep)),
            &PipelineConstants::default(),
        )
        .unwrap();
        (module.into_owned(), info.into_owned())
    }

    fn check(body: &str, ep: &str) -> Module {
        let source = alloc::format!(
            "
            struct Payload {{ x: vec4<f32>, y: vec4<f32> }}
            @group(0) @binding(0) var<uniform> a: Payload;
            @group(0) @binding(1) var<uniform> b: Payload;
            fn read_one(p: Payload) -> f32 {{return p.x.x;}}
            {body}"
        );
        lower_source(&source, ep).0
    }

    fn arity(m: &Module, n: &str) -> usize {
        m.functions
            .iter()
            .find(|&(_, f)| f.name.as_deref() == Some(n))
            .unwrap()
            .1
            .arguments
            .len()
    }

    fn assert_no_aggregate_loads(m: &Module, info: &ModuleInfo) {
        for (h, f) in m.functions.iter() {
            let fn_info = &info[h];
            for (e, expr) in f.expressions.iter() {
                if matches!(*expr, Expression::Load { .. }) {
                    let ty = fn_info[e].ty.inner_with(&m.types);
                    assert!(
                        !matches!(*ty, TypeInner::Struct { .. } | TypeInner::Array { .. }),
                        "unexpected aggregate Load of {ty:?} in {:?}",
                        f.name
                    );
                }
            }
        }
        for (idx, ep) in m.entry_points.iter().enumerate() {
            let ep_info = info.get_entry_point(idx);
            for (e, expr) in ep.function.expressions.iter() {
                if matches!(*expr, Expression::Load { .. }) {
                    let ty = ep_info[e].ty.inner_with(&m.types);
                    assert!(
                        !matches!(*ty, TypeInner::Struct { .. } | TypeInner::Array { .. }),
                        "unexpected aggregate Load of {ty:?} in entry point {}",
                        ep.name
                    );
                }
            }
        }
    }

    #[test]
    fn regular_path_keeps_the_aggregate() {
        let src = "struct Payload { x: vec4<f32> }
            @group(0) @binding(0) var<uniform> a: Payload;
            fn read_one(p: Payload) -> f32 {return p.x.x;}
            @fragment fn fs()->@location(0) f32 {return read_one(a);}";
        let m = crate::front::wgsl::parse_str(src).unwrap();
        let i = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&m)
            .unwrap();
        let (ordinary, _) = process_overrides(
            &m,
            &i,
            Some((ir::ShaderStage::Fragment, "fs")),
            &PipelineConstants::default(),
        )
        .unwrap();
        assert!(matches!(ordinary, Cow::Borrowed(_)));
        assert_eq!(arity(&ordinary, "read_one"), 1);
    }

    #[test]
    fn forwards_and_keeps_other_arguments() {
        let m = check(
            "
          fn pass_through(x:f32,p:Payload,y:f32,q:Payload)->f32 {
            let scale = x*y;
            if scale>0.0 {return read_one(p)+q.y.w*scale;}
            return p.y.z;
          }
          @fragment fn fs()->@location(0) f32{return pass_through(1.,a,2.,b);}",
            "fs",
        );
        assert_eq!(arity(&m, "read_one"), 0);
        assert_eq!(arity(&m, "pass_through"), 2);
        for f in m
            .functions
            .iter()
            .map(|(_, f)| f)
            .chain(m.entry_points.iter().map(|e| &e.function))
        {
            assert!(!f.expressions.iter().any(|(_,e)|matches!(*e,Expression::Load{pointer} if matches!(f.expressions[pointer],Expression::GlobalVariable(_)))));
        }
    }
    #[test]
    fn distinct_bindings_across_control_flow() {
        let m = check(
            "
          @fragment fn fs(@location(0) x:f32)->@location(0) f32{
            if x<1.0 {return read_one(a);}
            loop {switch u32(x) {case 0u: {return read_one(b);} default:{break;}} break;}
            return read_one(a);
          }",
            "fs",
        );
        assert_eq!(arity(&m, "read_one"), 1);
    }
    #[test]
    fn mixed_with_changed_copy() {
        let m = check(
            "@fragment fn fs()->@location(0) f32 {
          var c = a; c.x.x=3.;return read_one(a)+read_one(c);
        }",
            "fs",
        );
        assert_eq!(arity(&m, "read_one"), 1);
    }
    #[test]
    fn storage_is_not_uniform() {
        let m = check(
            "@group(1) @binding(1) var<storage,read> c:Payload;
          @fragment fn fs()->@location(0) f32 {return read_one(c);}",
            "fs",
        );
        assert_eq!(arity(&m, "read_one"), 1);
    }
    #[test]
    fn chooses_the_live_entry_binding() {
        let src = "@fragment fn first()->@location(0) f32{return read_one(a);}
            @fragment fn second()->@location(0) f32{return read_one(b);}";
        for (idx, entry) in ["first", "second"].iter().enumerate() {
            let m = check(src, entry);
            assert_eq!(arity(&m, "read_one"), 0);
            assert_eq!(m.global_variables.len(), 1);
            assert_eq!(
                m.global_variables
                    .iter()
                    .next()
                    .unwrap()
                    .1
                    .binding
                    .unwrap()
                    .binding,
                idx as u32
            );
        }
    }
    #[test]
    fn only_reachable_callers_contribute_bindings() {
        let src = "
            fn left() -> f32 { return read_one(a); }
            fn right() -> f32 { return read_one(b); }
            @fragment fn first()->@location(0) f32 {return left();}
            @fragment fn second()->@location(0) f32 {return right();}";
        for (binding, entry) in ["first", "second"].iter().enumerate() {
            let m = check(src, entry);
            assert_eq!(arity(&m, "read_one"), 0);
            assert_eq!(m.global_variables.len(), 1);
            let (_, global) = m.global_variables.iter().next().unwrap();
            assert_eq!(global.binding.unwrap().binding, binding as u32);
        }
    }

    #[test]
    fn reachable_zero_argument_caller_can_introduce_a_second_binding() {
        let m = check(
            "fn other() -> f32 {return read_one(b);}
            @fragment fn fs()->@location(0) f32 {return read_one(a) + other();}",
            "fs",
        );
        assert_eq!(arity(&m, "read_one"), 1);
        assert_eq!(m.global_variables.len(), 2);
    }

    #[test]
    fn shared_snapshot_forwarded_to_a_mixed_call_stays_a_value() {
        let m = check(
            "fn forward(v: Payload) -> f32 {return read_one(v);}
            @fragment fn fs()->@location(0) f32 {
                let input = a;
                var changed = input;
                changed.x.x += 1.;
                return forward(input) + read_one(changed);
            }",
            "fs",
        );
        assert_eq!(arity(&m, "read_one"), 1);
        assert_eq!(arity(&m, "forward"), 1);
    }

    #[test]
    fn named_snapshot_without_another_user_is_eliminated() {
        let m = check(
            "@fragment fn fs()->@location(0) f32 {let snapshot = a; return read_one(snapshot);}",
            "fs",
        );
        assert_eq!(arity(&m, "read_one"), 0);
        assert!(!m.entry_points[0]
            .function
            .expressions
            .iter()
            .any(|(_, e)| matches!(*e, Expression::Load { .. })));
    }

    #[test]
    fn override_and_whole_value_use() {
        let m = check(
            "override choose: bool = true;
          fn read_pair(c: Payload) -> Payload { if choose {return c;} return Payload(c.y,c.x);}
          @fragment fn fs()->@location(0) f32 {return read_pair(a).x.y;}",
            "fs",
        );
        assert_eq!(arity(&m, "read_pair"), 1);
        let (_, f) = m
            .functions
            .iter()
            .find(|&(_, f)| f.name.as_deref() == Some("read_pair"))
            .unwrap();
        assert!(f
            .expressions
            .iter()
            .all(|(_, e)| !matches!(e, Expression::Override(_))));
        assert!(f
            .expressions
            .iter()
            .any(|(_, e)| matches!(*e, Expression::FunctionArgument(0))));
    }

    #[test]
    fn nested_struct_chain_avoids_intermediate_aggregate_load() {
        let src = "
            struct AtmosphereMedium { rayleigh: vec4<f32>, scale: f32 }
            struct View { atmosphere: AtmosphereMedium, lightDir: vec3<f32>, exposure: f32 }
            struct AtmosphereTableView { view: View, extra: vec4<f32> }
            @group(0) @binding(0) var<uniform> parameters: AtmosphereTableView;
            fn read_light(scene: AtmosphereTableView) -> vec3<f32> {
                return scene.view.lightDir * scene.view.atmosphere.scale;
            }
            @fragment fn fs() -> @location(0) vec4<f32> {
                return vec4<f32>(read_light(parameters), 1.0);
            }";
        let (m, info) = lower_source(src, "fs");
        assert_eq!(arity(&m, "read_light"), 0);
        assert_no_aggregate_loads(&m, &info);
    }

    #[test]
    fn sub_struct_argument_forwarding_from_global_and_parent_param() {
        let src = "
            struct AtmosphereMedium { rayleigh: vec4<f32>, scale: f32 }
            struct View { atmosphere: AtmosphereMedium, lightDir: vec3<f32>, exposure: f32 }
            struct AtmosphereTableView { view: View, extra: vec4<f32> }
            @group(0) @binding(0) var<uniform> parameters: AtmosphereTableView;
            fn eval_medium(m: AtmosphereMedium, mu: f32) -> f32 {
                return m.rayleigh.x * mu + m.scale;
            }
            fn eval_view(v: View, mu: f32) -> f32 {
                return eval_medium(v.atmosphere, mu) + v.lightDir.y;
            }
            fn eval_scene(s: AtmosphereTableView, mu: f32) -> f32 {
                return eval_view(s.view, mu) + s.extra.w;
            }
            @fragment fn fs(@location(0) mu: f32) -> @location(0) f32 {
                return eval_scene(parameters, mu)
                    + eval_medium(parameters.view.atmosphere, mu);
            }";
        let (m, info) = lower_source(src, "fs");
        assert_eq!(arity(&m, "eval_medium"), 1);
        assert_eq!(arity(&m, "eval_view"), 1);
        assert_eq!(arity(&m, "eval_scene"), 1);
        assert_no_aggregate_loads(&m, &info);
    }

    #[test]
    fn sub_struct_different_paths_in_same_uniform_stay_parameters() {
        let src = "
            struct Medium { rayleigh: vec4<f32>, scale: f32 }
            struct Pair { first: Medium, second: Medium }
            @group(0) @binding(0) var<uniform> pair: Pair;
            fn read_medium(m: Medium) -> f32 { return m.scale; }
            @fragment fn fs() -> @location(0) f32 {
                return read_medium(pair.first) + read_medium(pair.second);
            }";
        let (m, _) = lower_source(src, "fs");
        assert_eq!(arity(&m, "read_medium"), 1);
    }

    #[test]
    fn nested_field_whole_value_use_loads_only_that_sub_struct() {
        let src = "
            struct AtmosphereMedium { rayleigh: vec4<f32>, scale: f32 }
            struct View { atmosphere: AtmosphereMedium, lightDir: vec3<f32>, exposure: f32 }
            struct AtmosphereTableView { view: View, extra: vec4<f32> }
            @group(0) @binding(0) var<uniform> parameters: AtmosphereTableView;
            fn extract_medium(scene: AtmosphereTableView) -> AtmosphereMedium {
                let m = scene.view.atmosphere;
                return m;
            }
            @fragment fn fs() -> @location(0) f32 {
                return extract_medium(parameters).scale;
            }";
        let (m, info) = lower_source(src, "fs");
        assert_eq!(arity(&m, "extract_medium"), 0);
        let (h, f) = m
            .functions
            .iter()
            .find(|&(_, f)| f.name.as_deref() == Some("extract_medium"))
            .unwrap();
        let fn_info = &info[h];
        let mut loaded_structs = Vec::new();
        for (e, expr) in f.expressions.iter() {
            if matches!(*expr, Expression::Load { .. }) {
                if let Some(ty_h) = fn_info[e].ty.handle() {
                    if matches!(m.types[ty_h].inner, TypeInner::Struct { .. }) {
                        loaded_structs.push(m.types[ty_h].name.as_deref());
                    }
                }
            }
        }
        assert_eq!(loaded_structs, vec![Some("AtmosphereMedium")]);
    }

    #[test]
    fn nested_dynamic_array_element_struct_chain_avoids_copy() {
        let src = "
            struct Light { color: vec4<f32>, intensity: f32 }
            struct Scene { lights: array<Light, 4> }
            @group(0) @binding(0) var<uniform> scene: Scene;
            fn read_light(s: Scene, idx: u32) -> vec4<f32> {
                let l = s.lights[idx];
                return l.color * l.intensity;
            }
            @fragment fn fs(@location(0) @interpolate(flat) idx: u32) -> @location(0) vec4<f32> {
                return read_light(scene, idx % 4u);
            }";
        let (m, info) = lower_source(src, "fs");
        assert_eq!(arity(&m, "read_light"), 1);
        assert_no_aggregate_loads(&m, &info);
    }

    #[test]
    fn entry_point_named_sub_struct_snapshot_is_sunk() {
        let src = "
            struct View { lightDir: vec3<f32>, exposure: f32 }
            struct AtmosphereTableView { view: View, extra: vec4<f32> }
            @group(0) @binding(0) var<uniform> parameters: AtmosphereTableView;
            @fragment fn fs() -> @location(0) f32 {
                let v = parameters.view;
                return v.lightDir.x * v.exposure;
            }";
        let (m, info) = lower_source(src, "fs");
        assert_no_aggregate_loads(&m, &info);
    }
}
