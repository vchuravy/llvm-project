module m_unparse
  real :: x, y
  !$example track x => y
contains
  subroutine s
    !dir$ example callback(handler=s, priority=1 + 2)
  end
end
