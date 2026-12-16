; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"

; Function Attrs: nounwind
define ptx_kernel void @vadd_kernel(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, i32 %3, ptr addrspace(1) readnone captures(none) %4, ptr addrspace(1) readnone captures(none) %5) local_unnamed_addr #0 !dbg !4 {
  %7 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %8 = shl i32 %7, 10, !dbg !13
  %9 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %10 = shl nuw nsw i32 %9, 2, !dbg !14
  %11 = and i32 %10, 508, !dbg !14
  %12 = or disjoint i32 %11, %8, !dbg !15
  %13 = or disjoint i32 %12, 1, !dbg !15
  %14 = or disjoint i32 %12, 2, !dbg !15
  %15 = or disjoint i32 %12, 3, !dbg !15
  %16 = or disjoint i32 %12, 512, !dbg !15
  %17 = or disjoint i32 %12, 513, !dbg !15
  %18 = or disjoint i32 %12, 514, !dbg !15
  %19 = or disjoint i32 %12, 515, !dbg !15
  %20 = icmp slt i32 %12, %3, !dbg !16
  %21 = icmp slt i32 %13, %3, !dbg !16
  %22 = icmp slt i32 %14, %3, !dbg !16
  %23 = icmp slt i32 %15, %3, !dbg !16
  %24 = icmp slt i32 %16, %3, !dbg !16
  %25 = icmp slt i32 %17, %3, !dbg !16
  %26 = icmp slt i32 %18, %3, !dbg !16
  %27 = icmp slt i32 %19, %3, !dbg !16
  %28 = sext i32 %12 to i64, !dbg !17
  %29 = getelementptr float, ptr addrspace(1) %0, i64 %28, !dbg !17
  %30 = sext i32 %13 to i64, !dbg !17
  %31 = getelementptr float, ptr addrspace(1) %0, i64 %30, !dbg !17
  %32 = sext i32 %14 to i64, !dbg !17
  %33 = getelementptr float, ptr addrspace(1) %0, i64 %32, !dbg !17
  %34 = sext i32 %15 to i64, !dbg !17
  %35 = getelementptr float, ptr addrspace(1) %0, i64 %34, !dbg !17
  %36 = sext i32 %16 to i64, !dbg !17
  %37 = getelementptr float, ptr addrspace(1) %0, i64 %36, !dbg !17
  %38 = sext i32 %17 to i64, !dbg !17
  %39 = getelementptr float, ptr addrspace(1) %0, i64 %38, !dbg !17
  %40 = sext i32 %18 to i64, !dbg !17
  %41 = getelementptr float, ptr addrspace(1) %0, i64 %40, !dbg !17
  %42 = sext i32 %19 to i64, !dbg !17
  %43 = getelementptr float, ptr addrspace(1) %0, i64 %42, !dbg !17
  %44 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %29, i1 %20) #2, !dbg !18
  %45 = bitcast i32 %44 to float, !dbg !18
  %46 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %31, i1 %21) #2, !dbg !18
  %47 = bitcast i32 %46 to float, !dbg !18
  %48 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %33, i1 %22) #2, !dbg !18
  %49 = bitcast i32 %48 to float, !dbg !18
  %50 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %35, i1 %23) #2, !dbg !18
  %51 = bitcast i32 %50 to float, !dbg !18
  %52 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %37, i1 %24) #2, !dbg !18
  %53 = bitcast i32 %52 to float, !dbg !18
  %54 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %39, i1 %25) #2, !dbg !18
  %55 = bitcast i32 %54 to float, !dbg !18
  %56 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %41, i1 %26) #2, !dbg !18
  %57 = bitcast i32 %56 to float, !dbg !18
  %58 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %43, i1 %27) #2, !dbg !18
  %59 = bitcast i32 %58 to float, !dbg !18
  %60 = getelementptr float, ptr addrspace(1) %1, i64 %28, !dbg !19
  %61 = getelementptr float, ptr addrspace(1) %1, i64 %30, !dbg !19
  %62 = getelementptr float, ptr addrspace(1) %1, i64 %32, !dbg !19
  %63 = getelementptr float, ptr addrspace(1) %1, i64 %34, !dbg !19
  %64 = getelementptr float, ptr addrspace(1) %1, i64 %36, !dbg !19
  %65 = getelementptr float, ptr addrspace(1) %1, i64 %38, !dbg !19
  %66 = getelementptr float, ptr addrspace(1) %1, i64 %40, !dbg !19
  %67 = getelementptr float, ptr addrspace(1) %1, i64 %42, !dbg !19
  %68 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %60, i1 %20) #2, !dbg !20
  %69 = bitcast i32 %68 to float, !dbg !20
  %70 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %61, i1 %21) #2, !dbg !20
  %71 = bitcast i32 %70 to float, !dbg !20
  %72 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %62, i1 %22) #2, !dbg !20
  %73 = bitcast i32 %72 to float, !dbg !20
  %74 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %63, i1 %23) #2, !dbg !20
  %75 = bitcast i32 %74 to float, !dbg !20
  %76 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %64, i1 %24) #2, !dbg !20
  %77 = bitcast i32 %76 to float, !dbg !20
  %78 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %65, i1 %25) #2, !dbg !20
  %79 = bitcast i32 %78 to float, !dbg !20
  %80 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %66, i1 %26) #2, !dbg !20
  %81 = bitcast i32 %80 to float, !dbg !20
  %82 = tail call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"(ptr addrspace(1) %67, i1 %27) #2, !dbg !20
  %83 = bitcast i32 %82 to float, !dbg !20
  %84 = fmul float %69, 2.000000e+00, !dbg !21
  %85 = fmul float %71, 2.000000e+00, !dbg !21
  %86 = fmul float %73, 2.000000e+00, !dbg !21
  %87 = fmul float %75, 2.000000e+00, !dbg !21
  %88 = fmul float %77, 2.000000e+00, !dbg !21
  %89 = fmul float %79, 2.000000e+00, !dbg !21
  %90 = fmul float %81, 2.000000e+00, !dbg !21
  %91 = fmul float %83, 2.000000e+00, !dbg !21
  %92 = fadd float %84, %45, !dbg !24
  %93 = fadd float %85, %47, !dbg !24
  %94 = fadd float %86, %49, !dbg !24
  %95 = fadd float %87, %51, !dbg !24
  %96 = fadd float %88, %53, !dbg !24
  %97 = fadd float %89, %55, !dbg !24
  %98 = fadd float %90, %57, !dbg !24
  %99 = fadd float %91, %59, !dbg !24
  %100 = getelementptr float, ptr addrspace(1) %2, i64 %28, !dbg !25
  %101 = getelementptr float, ptr addrspace(1) %2, i64 %30, !dbg !25
  %102 = getelementptr float, ptr addrspace(1) %2, i64 %32, !dbg !25
  %103 = getelementptr float, ptr addrspace(1) %2, i64 %34, !dbg !25
  %104 = getelementptr float, ptr addrspace(1) %2, i64 %36, !dbg !25
  %105 = getelementptr float, ptr addrspace(1) %2, i64 %38, !dbg !25
  %106 = getelementptr float, ptr addrspace(1) %2, i64 %40, !dbg !25
  %107 = getelementptr float, ptr addrspace(1) %2, i64 %42, !dbg !25
  %108 = bitcast float %92 to i32, !dbg !26
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %108, ptr addrspace(1) %100, i1 %20) #2, !dbg !26
  %109 = bitcast float %93 to i32, !dbg !26
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %109, ptr addrspace(1) %101, i1 %21) #2, !dbg !26
  %110 = bitcast float %94 to i32, !dbg !26
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %110, ptr addrspace(1) %102, i1 %22) #2, !dbg !26
  %111 = bitcast float %95 to i32, !dbg !26
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %111, ptr addrspace(1) %103, i1 %23) #2, !dbg !26
  %112 = bitcast float %96 to i32, !dbg !26
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %112, ptr addrspace(1) %104, i1 %24) #2, !dbg !26
  %113 = bitcast float %97 to i32, !dbg !26
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %113, ptr addrspace(1) %105, i1 %25) #2, !dbg !26
  %114 = bitcast float %98 to i32, !dbg !26
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %114, ptr addrspace(1) %106, i1 %26) #2, !dbg !26
  %115 = bitcast float %99 to i32, !dbg !26
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %115, ptr addrspace(1) %107, i1 %27) #2, !dbg !26
  ret void, !dbg !27
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

attributes #0 = { nounwind "nvvm.reqntid"="128" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "triton_vadd.py", directory: "/kscope/src")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 1}
!4 = distinct !DISubprogram(name: "vadd_kernel", linkageName: "vadd_kernel", scope: !1, file: !1, line: 11, type: !5, scopeLine: 11, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(cc: DW_CC_normal, types: !6)
!6 = !{null, !7, !7, !7, !9, !10, !10}
!7 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !8, size: 64, dwarfAddressSpace: 1)
!8 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !11, size: 64, dwarfAddressSpace: 1)
!11 = !DIBasicType(name: "unknown_type", encoding: DW_ATE_signed)
!12 = !DILocation(line: 12, column: 24, scope: !4)
!13 = !DILocation(line: 13, column: 17, scope: !4)
!14 = !DILocation(line: 13, column: 38, scope: !4)
!15 = !DILocation(line: 13, column: 25, scope: !4)
!16 = !DILocation(line: 14, column: 18, scope: !4)
!17 = !DILocation(line: 15, column: 24, scope: !4)
!18 = !DILocation(line: 15, column: 16, scope: !4)
!19 = !DILocation(line: 16, column: 24, scope: !4)
!20 = !DILocation(line: 16, column: 16, scope: !4)
!21 = !DILocation(line: 7, column: 19, scope: !22, inlinedAt: !23)
!22 = distinct !DILexicalBlockFile(scope: !4, file: !1, discriminator: 0)
!23 = !DILocation(line: 17, column: 22, scope: !22)
!24 = !DILocation(line: 7, column: 15, scope: !22, inlinedAt: !23)
!25 = !DILocation(line: 18, column: 23, scope: !4)
!26 = !DILocation(line: 18, column: 29, scope: !4)
!27 = !DILocation(line: 18, column: 4, scope: !4)
