// Fixed-capacity storage for one GPU thread. The clipping of a quad
// against four planes has at most eight vertices. Larger scene/contact
// arrays are checked separately before inserting.
pub type Vec<T> = Stack<T, 12>;
// The host and the PTX kernel use the same stride formula. Each thread
// gets one disjoint arena. Only initialized prefixes are exposed as slices.
pub struct Arena<'a>(pub &'a mut [core::mem::MaybeUninit<u64>]);
pub struct SceneList<'a, T: Copy, const N: usize = 512> {
    data: &'a mut [core::mem::MaybeUninit<T>],
    len: usize,
}
impl<'a> Arena<'a> {
    pub fn take<T: Copy, const N: usize>(
        &mut self,
        n: usize,
    ) -> Result<SceneList<'a, T, N>, &'static str> {
        if n > N || core::mem::align_of::<T>() > 8 {
            return Err("invalid scratch layout");
        }
        let words = (n * core::mem::size_of::<T>()).div_ceil(8);
        let (head, rest) = core::mem::take(&mut self.0)
            .split_at_mut_checked(words)
            .ok_or("contact scratch exhausted")?;
        self.0 = rest;
        // SAFETY: aligned arena, disjoint chunks, no initialized T required.
        let data = unsafe { core::slice::from_raw_parts_mut(head.as_mut_ptr().cast(), n) };
        Ok(SceneList { data, len: 0 })
    }
}
impl<T: Copy, const N: usize> SceneList<'_, T, N> {
    pub fn clear(&mut self) {
        self.len = 0
    }
    pub fn push(&mut self, value: T) {
        self.data[self.len].write(value);
        self.len += 1
    }
}
impl<T: Copy, const N: usize> core::ops::Deref for SceneList<'_, T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: push initializes the prefix and clear resets its length.
        unsafe { core::slice::from_raw_parts(self.data.as_ptr().cast(), self.len) }
    }
}
impl<T: Copy, const N: usize> core::ops::DerefMut for SceneList<'_, T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, exclusive ownership of this world's scratch.
        unsafe { core::slice::from_raw_parts_mut(self.data.as_mut_ptr().cast(), self.len) }
    }
}
#[derive(Clone, Copy)]
pub struct Stack<T: Copy + Default, const CAP: usize> {
    data: [T; CAP],
    len: usize,
}
impl<T: Copy + Default, const CAP: usize> Stack<T, CAP> {
    pub fn new() -> Self {
        Self {
            data: [T::default(); CAP],
            len: 0,
        }
    }
    pub fn push(&mut self, x: T) {
        self.data[self.len] = x;
        self.len += 1
    }
}
impl<T: Copy + Default, const CAP: usize> core::ops::Deref for Stack<T, CAP> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.data[..self.len]
    }
}
impl<T: Copy + Default, const CAP: usize> core::ops::DerefMut for Stack<T, CAP> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.data[..self.len]
    }
}
impl<T: Copy + Default, const CAP: usize> IntoIterator for Stack<T, CAP> {
    type Item = T;
    type IntoIter = core::iter::Take<core::array::IntoIter<T, CAP>>;
    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter().take(self.len)
    }
}
impl<T: Copy + Default, const CAP: usize> FromIterator<T> for Stack<T, CAP> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut out = Self::new();
        for x in iter {
            out.push(x)
        }
        out
    }
}
macro_rules! vec {
 () => {Vec::new()};
 ($x:expr;$len:expr)=>{{let mut a=Vec::new();for _ in 0..$len{a.push($x)} a}};
 ($($x:expr),+ $(,)?)=>{{let mut a=Vec::new();$(a.push($x);)+ a}};
}

impl<T: Copy + Default, const CAP: usize> Default for Stack<T, CAP> {
    fn default() -> Self {
        Self::new()
    }
}
