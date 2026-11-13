! Check the semantic errors in the directives of a plugin loaded with
! `flang -fc1 -load`: flang checks the names and constants the plugin found
! against the kinds it asked for.

! REQUIRES: plugins, examples
! XFAIL: system-aix
! UNSUPPORTED: system-windows

! RUN: rm -rf %t && mkdir -p %t
! RUN: not %flang_fc1 -load %llvmshlibdir/flangDirectivesPlugin%pluginext \
! RUN:   -fsyntax-only -module-dir %t %s 2>&1 | FileCheck %s

module m_errors
  real :: x
  integer :: n
  type t
  end type
  interface gen
    module procedure gen1, gen2
  end interface
  ! CHECK: error: A 'example callback' directive must name what it applies to, or appear in a subprogram
  !dir$ example callback(handler=gen1)
contains
  subroutine gen1(a)
    integer :: a
  end
  subroutine gen2(a)
    real :: a
  end
  subroutine s(dummy, pp)
    external dummy
    procedure(), pointer :: pp
    integer :: sf, i
    sf(i) = i
    ! CHECK: error: Must be an integer constant
    !dir$ example callback(handler=s, priority=1.5)
    ! CHECK: error: Must be a scalar constant expression
    !dir$ example callback(handler=s, priority=n)
    ! CHECK: error: Must be a character constant
    !dir$ example callback(handler=s, tag=1)
    ! CHECK: error: 'x' is not a procedure
    !dir$ example callback(handler=x)
    ! CHECK: error: 's' is not a variable
    !dir$ example track s
    ! CHECK: error: 't' is not a variable
    !dir$ example track x => t
    ! CHECK: error: 'undeclared' is not declared
    !dir$ example callback(handler=undeclared)
    ! CHECK: error: COMMON block /nocommon/ is not declared
    !dir$ example note(/nocommon/, text="x")
    ! CHECK: error: 'gen' is a generic interface; argument 'handler' must name a specific procedure
    !dir$ example callback(handler=gen)
    ! CHECK: error: 'gen' is a generic interface; a 'example callback' directive with procedure arguments must name one of its specific procedures
    !dir$ example callback(gen, handler=s)
    ! CHECK: error: 'dummy' must be a subprogram or an external procedure
    !dir$ example callback(handler=dummy)
    ! CHECK: error: 'pp' must be a subprogram or an external procedure
    !dir$ example callback(handler=pp)
    ! CHECK: error: 'sf' must be a subprogram or an external procedure
    !dir$ example callback(handler=sf)
  end
end
